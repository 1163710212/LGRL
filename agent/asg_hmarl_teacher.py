from __future__ import annotations

import ast
import hashlib
import json
import logging
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests

from .asg_hmarl_tools import (
    SectorIndicatorConfig,
    TitleNewsIndex,
    coerce_discrete_scores,
    compute_sector_price_indicators,
    env_absolute_day,
    news_sentiment_score,
    softmax_scores,
)

LLM_INDICATOR_SIGNIFICANT_DIGITS = 5
LLM_INDICATOR_INTERNAL_ROUND_DIGITS = 12
LOGGER = logging.getLogger(__name__)


def _zscore(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return arr
    std = float(np.std(arr))
    if std <= 1e-12:
        return np.zeros_like(arr)
    return (arr - float(np.mean(arr))) / std


def _quantize(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    out = np.zeros(arr.size, dtype=np.int64)
    out[arr <= -0.75] = -2
    out[(arr > -0.75) & (arr <= -0.20)] = -1
    out[(arr >= 0.20) & (arr < 0.75)] = 1
    out[arr >= 0.75] = 2
    return out


def _round_significant(value: Any, digits: int = LLM_INDICATOR_SIGNIFICANT_DIGITS) -> float:
    number = float(value)
    if not np.isfinite(number):
        return 0.0
    if abs(number) <= 1e-12:
        return 0.0
    return float(f"{number:.{int(digits)}g}")


def _round_indicator_payload(payload: Any, digits: int = LLM_INDICATOR_SIGNIFICANT_DIGITS) -> Any:
    if isinstance(payload, dict):
        return {key: _round_indicator_payload(value, digits) for key, value in payload.items()}
    if isinstance(payload, np.ndarray):
        return _round_indicator_payload(payload.tolist(), digits)
    if isinstance(payload, (list, tuple)):
        return [_round_indicator_payload(value, digits) for value in payload]
    if isinstance(payload, (int, float, np.integer, np.floating)) and not isinstance(payload, bool):
        return _round_significant(payload, digits)
    return payload


@dataclass(frozen=True)
class LLMTeacherConfig:
    model: str = "llama3.1"
    endpoint: Optional[str] = "http://127.0.0.1:6014/api/generate"
    mode: str = "auto"  # auto | llm | heuristic
    request_timeout: float = 30.0
    max_retries: int = 1
    high_tau: float = 1.0
    low_tau: float = 1.0
    news_lookback_days: int = 1
    max_sector_titles: int = 8
    max_stock_titles: int = 4
    indicator_cfg: SectorIndicatorConfig = SectorIndicatorConfig()
    cache_path: Optional[str] = None
    cache_enabled: bool = True


class LocalScoreLLMClient:
    def __init__(
        self,
        *,
        model: str,
        endpoint: Optional[str],
        request_timeout: float,
        max_retries: int,
    ):
        self.model = str(model)
        self.endpoint = str(endpoint).strip() if endpoint else None
        self.request_timeout = float(request_timeout)
        self.max_retries = max(int(max_retries), 1)
        self.last_error: Optional[str] = None

    def generate(
        self,
        prompt: str,
        *,
        size: Optional[int] = None,
        score_parser: Optional[Callable[[Any, int], Optional[np.ndarray]]] = None,
    ) -> Optional[Any]:
        self.last_error = None
        if not self.endpoint:
            self.last_error = "LLM endpoint is not configured"
            return None
        payload = {"model": self.model, "prompt": prompt, "stream": False}
        if size is not None:
            payload["format"] = {
                "type": "array",
                "items": {"type": "integer", "enum": [-2, -1, 0, 1, 2]},
                "minItems": int(size),
                "maxItems": int(size),
            }
            payload["system"] = (
                f"Return only a JSON array of exactly {int(size)} integers from [-2, -1, 0, 1, 2]. "
                "Follow the candidate order. Return the scores themselves, with no code or explanation."
            )
            payload["options"] = {"temperature": 0}
        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.post(self.endpoint, json=payload, timeout=self.request_timeout)
                response.raise_for_status()
                data = response.json()
                if isinstance(data, dict) and "response" in data:
                    text = str(data["response"])
                else:
                    text = str(data)
                if score_parser is None or size is None:
                    self.last_error = None
                    return text
                scores = score_parser(text, int(size))
                if scores is not None and np.asarray(scores).reshape(-1).size == int(size):
                    self.last_error = None
                    return scores.astype(np.int64)
                self.last_error = (
                    f"expected {int(size)} integer scores in [-2, 2]; "
                    f"invalid response={text[:200]!r}"
                )
                payload["prompt"] = prompt + "\nThe previous response was invalid. " + payload["system"]
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
            LOGGER.warning(
                "[LLM Teacher] attempt %d/%d | model=%s endpoint=%s | %s",
                attempt, self.max_retries, self.model, self.endpoint, self.last_error,
            )
        return None


class PersistentTeacherScoreCache:
    """Market-sharded persistent cache for upper/lower LLM teacher scores."""

    def __init__(self, cache_path: Optional[str], *, enabled: bool = True):
        self.enabled = bool(enabled) and bool(cache_path)
        self.path = Path(str(cache_path)).expanduser().resolve() if cache_path else None
        self._payloads: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def market_key(market: Any) -> str:
        key = re.sub(r"[^a-z0-9_.-]+", "_", str(market).strip().lower())
        key = key.strip("._-")
        return key or "unknown"

    def path_for_market(self, market: Any) -> Optional[Path]:
        if self.path is None:
            return None
        market_key = self.market_key(market)
        if self.path.suffix:
            return self.path.with_name(f"{self.path.stem}.{market_key}{self.path.suffix}")
            
        return self.path / f"{market_key}.json"

    def _empty_payload(self, market: Any) -> Dict[str, Any]:
        return {"version": 2, "market": self.market_key(market), "items": {}}

    def _load(self, market: Any) -> Dict[str, Any]:
        market_key = self.market_key(market)
        if market_key in self._payloads:
            return self._payloads[market_key]
        payload = self._empty_payload(market_key)
        path = self.path_for_market(market_key)
        if not self.enabled or path is None or not path.exists():
            self._payloads[market_key] = payload
            return payload
        try:
            with path.open("r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict) and isinstance(loaded.get("items"), dict):
                payload = loaded
                payload.setdefault("version", 2)
                payload.setdefault("market", market_key)
        except Exception:
            payload = self._empty_payload(market_key)
        self._payloads[market_key] = payload
        return payload

    @staticmethod
    def _stable_identity(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                str(key): PersistentTeacherScoreCache._stable_identity(value[key])
                for key in sorted(value, key=lambda item: str(item))
            }
        if isinstance(value, np.ndarray):
            return PersistentTeacherScoreCache._stable_identity(value.tolist())
        if isinstance(value, (list, tuple)):
            return [PersistentTeacherScoreCache._stable_identity(item) for item in value]
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    def make_key(self, *, level: str, identity: Dict[str, Any], market: Any = "") -> str:
        market_key = self.market_key(market)
        level_key = str(level).strip().lower()
        payload = {
            "market": market_key,
            "level": level_key,
            "identity": self._stable_identity(identity),
        }
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        return f"{market_key}:{level_key}:{digest}"

    def get(self, key: str, size: int, *, market: Any = "") -> Optional[np.ndarray]:
        if not self.enabled:
            return None
        payload = self._load(market)
        items = payload.get("items", {})
        entry = items.get(str(key)) if isinstance(items, dict) else None
        if not isinstance(entry, dict):
            return None
        scores = coerce_discrete_scores(entry.get("scores"), size)
        return scores.astype(np.int64) if scores is not None else None

    def put(self, key: str, scores: np.ndarray, metadata: Dict[str, Any]) -> None:
        if not self.enabled or self.path is None:
            return
        market = metadata.get("market", "")
        payload = self._load(market)
        scores_arr = coerce_discrete_scores(scores, len(np.asarray(scores).reshape(-1)))
        if scores_arr is None:
            return
        items = payload.setdefault("items", {})
        if not isinstance(items, dict):
            items = {}
            payload["items"] = items
        items[str(key)] = {
            "scores": [int(x) for x in scores_arr.reshape(-1).tolist()],
            "metadata": metadata,
        }
        try:
            path = self.path_for_market(market)
            if path is None:
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_suffix(path.suffix + ".tmp")
            with tmp_path.open("w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
            tmp_path.replace(path)
        except Exception:
            return


class AllocationScoreTeacher:
    """Frozen allocation-score teacher for ASG-HMARL.

    Sector and stock news evidence is title-only.  Sector numeric features are
    produced from an aggregated sector price index and contain exactly two
    return metrics plus two risk metrics.
    """

    SECTOR_PROMPT = """
Role: Professional Financial Analyst.
Task: Evaluate Cash and candidate sectors, then assign ordinal allocation preference scores for hierarchical portfolio management.

Candidate order:
{candidate_order}
Sector return indicators:
{sector_returns}
Sector risk indicators:
{sector_risks}
Sector news:
{sector_titles}

Scoring scale:
-2 = strongly underweight, -1 = underweight, 0 = neutral, 1 = overweight, 2 = strongly overweight

Output requirements:
Return ONLY one JSON array of exactly {length} integers.
The first value is Cash and remaining values follow the sector order.
Use only values from [-2, -1, 0, 1, 2].
Do not output any explanation, label, markdown, code, or extra text.
"""

    STOCK_PROMPT = """
Role: Professional Financial Analyst.
Task: Evaluate stocks within a single sector and assign ordinal allocation preference scores using professional financial judgment.

Sector: {sector_name}
Sector budget: {sector_budget:.5g}
Stock order:
{stock_order}
Stock return indicators:
{stock_returns}
Stock risk indicators:
{stock_risks}
Stock news:
{stock_titles}

Scoring scale:
-2 = strongly underweight, -1 = underweight, 0 = neutral, 1 = overweight, 2 = strongly overweight

Output requirements:
Return ONLY one JSON array of exactly {length} integers.
The values follow the stock order.
Use only values from [-2, -1, 0, 1, 2].
Do not output any explanation, label, markdown, code, or extra text.
"""

    def __init__(
        self,
        *,
        num_sectors: int,
        sector_names: Sequence[Any],
        sector_to_indices: Sequence[np.ndarray],
        news_index: Optional[TitleNewsIndex],
        cfg: LLMTeacherConfig = LLMTeacherConfig(),
    ):
        self.num_sectors = int(num_sectors)
        self.sector_names = [str(x) for x in list(sector_names)[: self.num_sectors]]
        if len(self.sector_names) < self.num_sectors:
            self.sector_names.extend([f"Sector-{i}" for i in range(len(self.sector_names), self.num_sectors)])
        self.sector_to_indices = [np.asarray(idx, dtype=np.int64).reshape(-1) for idx in sector_to_indices]
        self.news_index = news_index
        self.cfg = cfg
        self.mode = str(cfg.mode).strip().lower() or "auto"
        if self.mode not in {"auto", "llm", "heuristic"}:
            self.mode = "auto"
        self.client = LocalScoreLLMClient(
            model=cfg.model,
            endpoint=cfg.endpoint,
            request_timeout=cfg.request_timeout,
            max_retries=cfg.max_retries,
        )
        self.cache = PersistentTeacherScoreCache(cfg.cache_path, enabled=cfg.cache_enabled)
        self.cache_hits = 0
        self.cache_misses = 0
        self.cache_writes = 0
        self._sector_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self._stock_cache: Dict[Tuple[int, int, int], np.ndarray] = {}

    def clear_cache(self) -> None:
        self._sector_cache.clear()
        self._stock_cache.clear()

    def _parse_scores(self, response: Any, size: int) -> Optional[np.ndarray]:
        if isinstance(response, str):
            text = response.strip()
            # Accept a fenced array, but never extract numbers from generated code.
            match = re.fullmatch(r"```(?:json|python)?\s*(.*?)\s*```", text, flags=re.DOTALL)
            if match:
                text = match.group(1).strip()
            for parser in (json.loads, ast.literal_eval):
                try:
                    response = parser(text)
                    break
                except Exception:
                    continue
            else:
                return None
        if not isinstance(response, (list, tuple, np.ndarray)):
            return None
        try:
            raw = np.asarray(response, dtype=object)
            if raw.ndim != 1 or raw.size != int(size):
                return None
            if any(
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                for value in raw
            ):
                return None
            scores = raw.astype(np.float64)
        except (TypeError, ValueError, OverflowError):
            return None
        if not np.all(np.isfinite(scores)) or not np.all(np.isin(scores, [-2, -1, 0, 1, 2])):
            return None
        return scores.astype(np.int64)

    def _sector_title_payload(self, env: Any, day: int) -> Dict[str, List[str]]:
        if self.news_index is None:
            return {name: [] for name in self.sector_names}
        absolute_day = env_absolute_day(env, day)
        return self.news_index.sector_title_payload(
            absolute_day,
            self.sector_names,
            lookback_days=self.cfg.news_lookback_days,
            max_titles_per_sector=self.cfg.max_sector_titles,
        )

    def _llm_indicator_cfg(self) -> SectorIndicatorConfig:
        return replace(self.cfg.indicator_cfg, round_digits=LLM_INDICATOR_INTERNAL_ROUND_DIGITS)

    def _stock_payload(self, env: Any, day: int, stock_indices: np.ndarray) -> Dict[str, Any]:
        absolute_day = env_absolute_day(env, day)
        prices = np.asarray(env.close_ary, dtype=np.float64)
        day = int(np.clip(int(day), 0, prices.shape[0] - 1))
        hist = prices[: day + 1]
        stock_order: List[str] = []
        stock_returns: List[float] = []
        stock_volatility: List[float] = []
        stock_max_drawdown: List[float] = []
        stock_titles: Dict[str, List[str]] = {}

        def _stock_return(px: np.ndarray, window: int) -> float:
            if px.size <= 1:
                return 0.0
            start = max(0, px.size - max(int(window), 1))
            return float(px[-1] / (px[start] + 1e-12) - 1.0)

        def _stock_volatility(px: np.ndarray, window: int) -> float:
            if px.size <= 2:
                return 0.0
            rets = px[1:] / (px[:-1] + 1e-12) - 1.0
            recent = rets[-min(rets.size, max(int(window), 1)) :]
            return float(np.std(recent, ddof=1)) if recent.size > 1 else 0.0

        def _stock_max_drawdown(px: np.ndarray, window: int) -> float:
            if px.size <= 1:
                return 0.0
            recent = px[-min(px.size, max(int(window), 1)) :]
            running_max = np.maximum.accumulate(recent)
            drawdown = 1.0 - recent / (running_max + 1e-12)
            return float(max(0.0, np.max(drawdown)))

        return_key = f"return_{int(self.cfg.indicator_cfg.short_window)}d"
        volatility_key = f"volatility_{int(self.cfg.indicator_cfg.volatility_window)}d"
        drawdown_key = f"max_drawdown_{int(self.cfg.indicator_cfg.drawdown_window)}d"

        for global_i in stock_indices.tolist():
            px = hist[:, int(global_i)]
            return_21d = _stock_return(px, self.cfg.indicator_cfg.short_window)
            volatility_21d = _stock_volatility(px, self.cfg.indicator_cfg.volatility_window)
            max_drawdown_21d = _stock_max_drawdown(px, self.cfg.indicator_cfg.drawdown_window)
            titles: List[str] = []
            ticker = f"Stock-{global_i}"
            if self.news_index is not None:
                ticker = self.news_index.ticker_for_index(int(global_i))
                titles = self.news_index.stock_titles(
                    absolute_day,
                    ticker,
                    lookback_days=self.cfg.news_lookback_days,
                    max_titles=self.cfg.max_stock_titles,
                )
            stock_label = str(ticker)
            stock_order.append(stock_label)
            stock_returns.append(_round_significant(return_21d))
            stock_volatility.append(_round_significant(volatility_21d))
            stock_max_drawdown.append(_round_significant(max_drawdown_21d))
            stock_titles[stock_label] = titles
        return {
            "order": stock_order,
            "returns": {return_key: stock_returns},
            "risks": {
                volatility_key: stock_volatility,
                drawdown_key: stock_max_drawdown,
            },
            "titles": stock_titles,
        }

    def _call_llm_scores(
        self,
        prompt: str,
        size: int,
        *,
        level: str,
        metadata: Dict[str, Any],
    ) -> Optional[np.ndarray]:
        if self.mode == "heuristic":
            return None
        market = metadata.get("market", "")
        cache_identity = {
            "model": self.cfg.model,
            "size": int(size),
            "metadata": metadata,
            "teacher_cfg": {
                "news_lookback_days": int(self.cfg.news_lookback_days),
                "max_sector_titles": int(self.cfg.max_sector_titles),
                "max_stock_titles": int(self.cfg.max_stock_titles),
                "indicator": {
                    "short_window": int(self.cfg.indicator_cfg.short_window),
                    "volatility_window": int(self.cfg.indicator_cfg.volatility_window),
                    "drawdown_window": int(self.cfg.indicator_cfg.drawdown_window),
                },
            },
        }
        cache_key = self.cache.make_key(
            level=level,
            identity=cache_identity,
            market=market,
        )
        cached = self.cache.get(cache_key, size, market=market)
        if cached is not None:
            self.cache_hits += 1
            return cached
        self.cache_misses += 1

        scores = self.client.generate(prompt, size=size, score_parser=self._parse_scores)
        if scores is not None:
            self.cache.put(
                cache_key,
                scores,
                {
                    "level": str(level),
                    "model": self.cfg.model,
                    **metadata,
                },
            )
            self.cache_writes += 1
        if scores is None and self.mode == "llm":
            raise RuntimeError(
                "LLM teacher failed to return valid allocation scores "
                f"(market={market}, level={level}, day={metadata.get('absolute_day')}, "
                f"expected_size={size}, model={self.cfg.model}, endpoint={self.cfg.endpoint}): "
                f"{self.client.last_error}"
            )
        return scores

    def _heuristic_sector_scores(self, env: Any, day: int) -> np.ndarray:
        indicators = compute_sector_price_indicators(
            env.close_ary,
            day,
            self.sector_to_indices,
            self.cfg.indicator_cfg,
        )
        ret_values = list(indicators["returns"].values())
        risk_values = list(indicators["risks"].values())
        ret_21d = np.asarray(ret_values[0], dtype=np.float64) if ret_values else np.zeros(self.num_sectors)
        volatility_21d = np.asarray(risk_values[0], dtype=np.float64) if len(risk_values) > 0 else np.zeros(self.num_sectors)
        max_drawdown_21d = np.asarray(risk_values[1], dtype=np.float64) if len(risk_values) > 1 else np.zeros(self.num_sectors)

        title_payload = self._sector_title_payload(env, day)
        news_signal = np.asarray(
            [news_sentiment_score(title_payload.get(name, [])) for name in self.sector_names],
            dtype=np.float64,
        )
        signal = (
            1.00 * _zscore(ret_21d)
            - 0.45 * _zscore(volatility_21d)
            - 0.55 * _zscore(max_drawdown_21d)
            + 0.25 * news_signal
        )
        sector_scores = _quantize(signal)
        average_signal = float(np.mean(signal)) if signal.size else 0.0
        average_risk = float(np.mean(_zscore(volatility_21d) + _zscore(max_drawdown_21d))) if signal.size else 0.0
        cash_score = 0
        if average_signal < -0.50:
            cash_score += 1
        if average_signal < -1.00 or average_risk > 0.75:
            cash_score += 1
        if average_signal > 0.75:
            cash_score -= 1
        cash_score = int(np.clip(cash_score, -2, 2))
        return np.concatenate([[cash_score], sector_scores], axis=0).astype(np.int64)

    def _heuristic_stock_scores(self, env: Any, day: int, sector_id: int, stock_indices: np.ndarray) -> np.ndarray:
        if stock_indices.size == 0:
            return np.zeros(0, dtype=np.int64)
        prices = np.asarray(env.close_ary, dtype=np.float64)
        day = int(np.clip(int(day), 0, prices.shape[0] - 1))
        hist = prices[: day + 1, stock_indices]
        return_21d: List[float] = []
        vol: List[float] = []
        mdd: List[float] = []
        news: List[float] = []
        absolute_day = env_absolute_day(env, day)
        for local_i, global_i in enumerate(stock_indices.tolist()):
            px = hist[:, local_i]
            if px.size <= 1:
                return_21d.append(0.0)
                vol.append(0.0)
                mdd.append(0.0)
            else:
                short_start = max(0, px.size - int(self.cfg.indicator_cfg.short_window))
                return_21d.append(float(px[-1] / (px[short_start] + 1e-12) - 1.0))
                rets = px[1:] / (px[:-1] + 1e-12) - 1.0
                recent = rets[-min(rets.size, int(self.cfg.indicator_cfg.volatility_window)) :]
                vol.append(float(np.std(recent, ddof=1)) if recent.size > 1 else 0.0)
                recent_px = px[-min(px.size, int(self.cfg.indicator_cfg.drawdown_window)) :]
                running_max = np.maximum.accumulate(recent_px)
                drawdown = 1.0 - recent_px / (running_max + 1e-12)
                mdd.append(float(max(0.0, np.max(drawdown))))
            titles: List[str] = []
            if self.news_index is not None:
                ticker = self.news_index.ticker_for_index(int(global_i))
                titles = self.news_index.stock_titles(
                    absolute_day,
                    ticker,
                    lookback_days=self.cfg.news_lookback_days,
                    max_titles=self.cfg.max_stock_titles,
                )
            news.append(news_sentiment_score(titles))
        signal = (
            1.0 * _zscore(return_21d)
            - 0.4 * _zscore(vol)
            - 0.4 * _zscore(mdd)
            + 0.2 * np.asarray(news)
        )
        return _quantize(signal).astype(np.int64)

    def sector_scores(self, env: Any, day: int) -> np.ndarray:
        absolute_day = env_absolute_day(env, day)
        cache_key = (id(env), int(absolute_day))
        cached = self._sector_cache.get(cache_key)
        if cached is not None:
            return cached.copy()

        indicators = compute_sector_price_indicators(
            env.close_ary,
            day,
            self.sector_to_indices,
            self._llm_indicator_cfg(),
        )
        sector_titles = self._sector_title_payload(env, day)
        prompt = self.SECTOR_PROMPT.format(
            candidate_order=json.dumps(["Cash", *self.sector_names], ensure_ascii=False),
            sector_returns=json.dumps(_round_indicator_payload(indicators["returns"]), ensure_ascii=False),
            sector_risks=json.dumps(_round_indicator_payload(indicators["risks"]), ensure_ascii=False),
            sector_titles=json.dumps(sector_titles, ensure_ascii=False),
            length=self.num_sectors + 1,
        )
        scores = self._call_llm_scores(
            prompt,
            self.num_sectors + 1,
            level="high",
            metadata={
                "market": str(getattr(env, "market", "")),
                "absolute_day": int(absolute_day),
                "sector_names": self.sector_names,
                "sector_to_indices": [[int(x) for x in idx.tolist()] for idx in self.sector_to_indices],
            },
        )
        if scores is None:
            scores = self._heuristic_sector_scores(env, day)
        self._sector_cache[cache_key] = scores.astype(np.int64).copy()
        return scores.astype(np.int64)

    def sector_prior(self, env: Any, day: int) -> np.ndarray:
        return softmax_scores(self.sector_scores(env, day), tau=self.cfg.high_tau, size=self.num_sectors + 1)

    def stock_scores(
        self,
        env: Any,
        day: int,
        sector_id: int,
        sector_budget: float,
    ) -> np.ndarray:
        sector_id = int(sector_id)
        stock_indices = self.sector_to_indices[sector_id]
        absolute_day = env_absolute_day(env, day)
        cache_key = (id(env), int(absolute_day), sector_id)
        cached = self._stock_cache.get(cache_key)
        if cached is not None and cached.size == stock_indices.size:
            return cached.copy()
        if stock_indices.size == 0:
            return np.zeros(0, dtype=np.int64)

        stock_payload = self._stock_payload(env, day, stock_indices)
        prompt = self.STOCK_PROMPT.format(
            sector_name=self.sector_names[sector_id],
            sector_budget=float(sector_budget),
            stock_order=json.dumps(stock_payload["order"], ensure_ascii=False),
            stock_returns=json.dumps(stock_payload["returns"], ensure_ascii=False),
            stock_risks=json.dumps(stock_payload["risks"], ensure_ascii=False),
            stock_titles=json.dumps(stock_payload["titles"], ensure_ascii=False),
            length=int(stock_indices.size),
        )
        scores = self._call_llm_scores(
            prompt,
            int(stock_indices.size),
            level="low",
            metadata={
                "market": str(getattr(env, "market", "")),
                "absolute_day": int(absolute_day),
                "sector_id": int(sector_id),
                "sector_name": self.sector_names[sector_id],
                "stock_indices": [int(x) for x in stock_indices.tolist()],
            },
        )
        if scores is None:
            scores = self._heuristic_stock_scores(env, day, sector_id, stock_indices)
        self._stock_cache[cache_key] = scores.astype(np.int64).copy()
        return scores.astype(np.int64)

    def stock_prior(
        self,
        env: Any,
        day: int,
        sector_id: int,
        sector_budget: float,
    ) -> np.ndarray:
        size = int(self.sector_to_indices[int(sector_id)].size)
        if size <= 0:
            return np.zeros(0, dtype=np.float32)
        scores = self.stock_scores(env, day, sector_id, sector_budget)
        return softmax_scores(scores, tau=self.cfg.low_tau, size=size)


__all__ = [
    "AllocationScoreTeacher",
    "LLMTeacherConfig",
    "LocalScoreLLMClient",
]
