import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
import httpx
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller

try:
  from arch import arch_model
except Exception:
  arch_model = None

try:
  from statsmodels.tsa.arima.model import ARIMA
except Exception:
  ARIMA = None

from db import get_supabase_client


SUPPORTED_TICKERS = {"VCI", "HPG", "CEO", "VIC"}
IPO_DATE_BY_TICKER = {
  "VIC": "2007-09-19",
  "HPG": "2007-11-15",
  "VCI": "2017-11-10",
  "CEO": "2014-10-29",
}
PRICE_CACHE_TTL_SECONDS = 45.0
PRICE_CACHE: Dict[Tuple[str, int], Tuple[float, pd.Series]] = {}


@dataclass
class ForecastPoint:
  date: str
  value: float
  lower: float
  upper: float


def _load_prices_from_supabase(ticker: str, days: int = 365) -> pd.Series:
  supabase = get_supabase_client()
  if not supabase:
    return pd.Series(dtype=float)

  from_ts = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
  try:
    resp = (
      supabase
      .table("stock_prices")
      .select("timestamp,close")
      .eq("ticker", ticker.upper())
      .gte("timestamp", from_ts)
      .order("timestamp")
      .execute()
    )
    rows = resp.data or []
    if not rows:
      return pd.Series(dtype=float)
    frame = pd.DataFrame(rows)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = frame.dropna(subset=["timestamp", "close"]).sort_values("timestamp")
    if len(frame) < 40:
      return pd.Series(dtype=float)
    return pd.Series(frame["close"].to_numpy(), index=frame["timestamp"])
  except Exception:
    return pd.Series(dtype=float)


def _extract_rows_payload(payload: object) -> List[dict]:
  if isinstance(payload, list):
    return [r for r in payload if isinstance(r, dict)]
  if isinstance(payload, dict):
    data = payload.get("data")
    if isinstance(data, list):
      return [r for r in data if isinstance(r, dict)]
  return []


def _load_prices_from_market_api(ticker: str, days: int = 365) -> pd.Series:
  cache_key = (ticker.upper(), int(days))
  now = time.monotonic()
  cached = PRICE_CACHE.get(cache_key)
  if cached and now - cached[0] <= PRICE_CACHE_TTL_SECONDS:
    return cached[1].copy()

  # Priority: explicit stock API base -> frontend origin -> known production URL.
  candidate_bases = []
  for base in [
    os.getenv("NEXT_STOCK_API_BASE"),
    os.getenv("FRONTEND_ORIGIN"),
    "https://nguyet-fin-engine.vercel.app",
  ]:
    if not base:
      continue
    normalized = str(base).rstrip("/")
    if normalized not in candidate_bases:
      candidate_bases.append(normalized)

  # Avoid huge full-history pulls first; they often timeout on serverless runtimes.
  effective_days = max(90, min(int(days), 1500))
  query_candidates = [
    f"days={effective_days}",
    "days=1095",
    "days=730",
    "days=365",
  ]

  for api_base in candidate_bases:
    for query in query_candidates:
      try:
        with httpx.Client(timeout=12.0) as client:
          resp = client.get(f"{api_base}/api/stocks/{ticker.upper()}?{query}")
          resp.raise_for_status()
          payload = resp.json()
        rows = _extract_rows_payload(payload)
        if len(rows) < 40:
          continue
        frame = pd.DataFrame(rows)
        if "timestamp" not in frame.columns:
          continue
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
        if pd.api.types.is_datetime64tz_dtype(frame["timestamp"]):
          frame["timestamp"] = frame["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None)
        if "adjusted_close" in frame.columns:
          frame["adj_close"] = pd.to_numeric(frame["adjusted_close"], errors="coerce")
        elif "adj_close" in frame.columns:
          frame["adj_close"] = pd.to_numeric(frame["adj_close"], errors="coerce")
        else:
          frame["adj_close"] = pd.to_numeric(frame.get("close"), errors="coerce")
        frame = frame.dropna(subset=["timestamp", "adj_close"]).sort_values("timestamp")
        series = pd.Series(frame["adj_close"].to_numpy(), index=frame["timestamp"])
        if len(series) >= 40:
          PRICE_CACHE[cache_key] = (now, series.copy())
          return series
      except Exception:
        continue
  return pd.Series(dtype=float)


def _load_prices_live_first(ticker: str, days: int = 365) -> pd.Series:
  market_series = _load_prices_from_market_api(ticker, days=days)
  if len(market_series) >= 40:
    return market_series
  # Last fallback for production resilience: reuse recently synchronized cloud prices.
  supabase_series = _load_prices_from_supabase(ticker, days=max(365, min(int(days), 1500)))
  if len(supabase_series) >= 40:
    return supabase_series
  return pd.Series(dtype=float)


def _days_from_ipo(ticker: str, min_days: int = 365) -> int:
  ipo_date = IPO_DATE_BY_TICKER.get(ticker.upper())
  if not ipo_date:
    return max(min_days, 3650)
  try:
    ipo_dt = pd.to_datetime(ipo_date).date()
    delta = (datetime.now(timezone.utc).date() - ipo_dt).days
    return max(min_days, int(delta) + 30)
  except Exception:
    return max(min_days, 3650)


def _rule_based_sentiment(news_text: str) -> float:
  pos = ["tăng", "bứt phá", "khởi sắc", "tích cực", "lạc quan", "mua ròng", "hồi phục"]
  neg = ["giảm", "lao dốc", "rủi ro", "tiêu cực", "bán ròng", "suy thoái", "thắt chặt"]
  text = news_text.lower()
  score = 0.0
  for w in pos:
    if w in text:
      score += 1.0
  for w in neg:
    if w in text:
      score -= 1.0
  return float(np.clip(score / 3.0, -3.0, 3.0))


def _ai_sentiment_score(news_text: str) -> float:
  api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
  if not api_key:
    return _rule_based_sentiment(news_text)
  try:
    import google.generativeai as genai

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-1.5-flash")
    prompt = (
      "Bạn là chuyên gia tài chính. Hãy chấm điểm sentiment thị trường chứng khoán "
      "trong đoạn tin sau trên thang từ -3 đến 3. Chỉ trả về một số duy nhất.\n\n"
      f"{news_text[:4000]}"
    )
    result = model.generate_content(prompt)
    raw = (result.text or "").strip().replace(",", ".")
    value = float(raw)
    return float(np.clip(value, -3.0, 3.0))
  except Exception:
    return _rule_based_sentiment(news_text)


def _fetch_recent_news_from_supabase(ticker: str) -> List[str]:
  supabase = get_supabase_client()
  if not supabase:
    return []
  try:
    resp = (
      supabase
      .table("blog_posts")
      .select("title,content")
      .eq("type", "news_feed")
      .or_(f"title.ilike.%{ticker}%,content.ilike.%{ticker}%")
      .order("created_at", desc=True)
      .limit(20)
      .execute()
    )
    rows = resp.data or []
    texts = []
    for row in rows:
      title = str(row.get("title") or "")
      content = str(row.get("content") or "")
      merged = f"{title}\n{content}".strip()
      if merged:
        texts.append(merged)
    return texts
  except Exception:
    return []


def compute_sentiment_score(ticker: str) -> float:
  news_texts = _fetch_recent_news_from_supabase(ticker)
  if not news_texts:
    return 0.0
  merged = "\n\n".join(news_texts)
  return _ai_sentiment_score(merged)


ModelMode = Literal["arima", "arima-garch"]


def _fit_price_model(prices: pd.Series, mode: ModelMode = "arima-garch", require_volatility: bool = True) -> Tuple[float, float, str]:
  prices = prices.dropna().astype(float)
  if len(prices) < 50:
    last = float(prices.iloc[-1]) if len(prices) else 100.0
    return last, max(last * 0.02, 1.0), "arima-lite"

  if ARIMA is not None:
    arima_model = ARIMA(prices, order=(2, 1, 2))
    arima_fit = arima_model.fit()
    arima_next = float(arima_fit.forecast(steps=1).iloc[0])
    base_model = "arima"
  else:
    # Fallback when statsmodels is unavailable.
    recent = prices.tail(20).pct_change().dropna().mean()
    arima_next = float(prices.iloc[-1] * (1 + recent))
    base_model = "arima-lite"

  if not require_volatility:
    sigma_next = max(float(prices.iloc[-1]) * 0.02, 1.0)
    return arima_next, sigma_next, base_model

  returns = prices.pct_change().dropna() * 100
  if len(returns) < 40:
    sigma_next = max(float(np.std(returns)) / 100 * prices.iloc[-1], 1.0)
    return arima_next, sigma_next, base_model

  if mode == "arima":
    sigma_next = max(float(np.std(returns)) / 100 * prices.iloc[-1], 1.0)
    return arima_next, sigma_next, base_model

  if arch_model is not None:
    garch = arch_model(returns, vol="Garch", p=1, q=1, mean="Constant", dist="normal")
    garch_fit = garch.fit(disp="off")
    variance = float(garch_fit.forecast(horizon=1).variance.iloc[-1, 0])
    sigma_pct = max(np.sqrt(max(variance, 1e-8)), 0.05)
    sigma_next = float(prices.iloc[-1] * (sigma_pct / 100))
    return arima_next, sigma_next, f"{base_model}-garch"
  else:
    sigma_next = max(float(np.std(returns)) / 100 * prices.iloc[-1], 1.0)
    return arima_next, sigma_next, base_model


def predict_with_arima_garch_sentiment(ticker: str, horizon: int = 7, model: ModelMode = "arima-garch"):
  ticker = ticker.upper()
  if ticker not in SUPPORTED_TICKERS:
    # Keep service flexible but warn in metadata.
    pass

  prices = _load_prices_live_first(ticker, days=_days_from_ipo(ticker, min_days=1095))
  if len(prices) < 40:
    return {
      "ticker": ticker,
      "model": "ARIMA + Sentiment" if model == "arima" else "ARIMA-GARCH + Sentiment",
      "forecast": [],
      "error": "No live market data from vnstock for this ticker",
    }
  sentiment_score = compute_sentiment_score(ticker)
  sentiment_weight = sentiment_score * float(prices.iloc[-1]) * 0.002

  arima_next, sigma, model_used = _fit_price_model(prices, mode=model)
  # Macro weighting: if sentiment is negative, discount forecast 2-3%.
  macro_penalty_pct = 0.0
  if sentiment_score < 0:
    macro_penalty_pct = 0.02 + min((abs(sentiment_score) / 3.0) * 0.01, 0.01)

  base_value = (arima_next + sentiment_weight) * (1 - macro_penalty_pct)
  base_value = max(base_value, 1.0)

  points: List[ForecastPoint] = []
  today = datetime.now(timezone.utc).date()
  for step in range(1, horizon + 1):
    decay = 1 / np.sqrt(step)
    step_value = base_value * (1 + 0.0008 * (step - 1))
    step_sigma = sigma * np.sqrt(step) * decay
    lower = max(step_value - 1.96 * step_sigma, 1.0)
    upper = step_value + 1.96 * step_sigma
    points.append(
      ForecastPoint(
        date=(today + timedelta(days=step)).isoformat(),
        value=float(step_value),
        lower=float(lower),
        upper=float(upper),
      )
    )

  # Market Reality Factor: if projected 7-day growth is too high, penalize by historical vol.
  projected_growth_7d = 0.0
  if points and prices.iloc[-1] > 0:
    projected_growth_7d = (points[-1].value - float(prices.iloc[-1])) / float(prices.iloc[-1])
  hist_vol_3y = float(prices.pct_change().dropna().std() * np.sqrt(252)) if len(prices) > 50 else 0.0
  penalty_rate = 0.0
  if projected_growth_7d > 0.15:
    penalty_rate = min(0.35, ((projected_growth_7d - 0.15) * 0.7) + max(0.0, hist_vol_3y - 0.35) * 0.5)
    adjusted_points: List[ForecastPoint] = []
    for p in points:
      adj_value = max(1.0, p.value * (1 - penalty_rate))
      adj_lower = max(1.0, p.lower * (1 - penalty_rate))
      adj_upper = max(adj_value, p.upper * (1 - penalty_rate))
      adjusted_points.append(ForecastPoint(date=p.date, value=float(adj_value), lower=float(adj_lower), upper=float(adj_upper)))
    points = adjusted_points

  uncertainty_pct = float(np.mean([(p.upper - p.lower) / p.value * 100 for p in points]))
  return {
    "ticker": ticker,
    "model": "ARIMA + Sentiment" if model == "arima" else "ARIMA-GARCH + Sentiment",
    "model_used": model_used,
    "sentiment_score": round(sentiment_score, 4),
    "sentiment_weight": round(float(sentiment_weight), 4),
    "macro_penalty_pct": round(float(macro_penalty_pct * 100), 4),
    "historical_volatility_3y": round(float(hist_vol_3y * 100), 4),
    "market_reality_penalty_rate": round(float(penalty_rate * 100), 4),
    "forecast_uncertainty_pct": round(uncertainty_pct, 4),
    "forecast": [p.__dict__ for p in points],
    "last_actual_close": float(prices.iloc[-1]),
    "last_actual_date": str(pd.to_datetime(prices.index[-1]).date()),
  }


def monte_carlo_risk(ticker: str, days: int = 30, simulations: int = 5000):
  symbol = ticker.upper()
  prices = _load_prices_live_first(symbol, days=_days_from_ipo(symbol, min_days=1095)).dropna()
  if len(prices) < 40:
    return {
      "ticker": ticker.upper(),
      "error": "No live market data from vnstock for this ticker",
      "var_95_pct": 0.0,
      "cvar_95_pct": 0.0,
      "current_price": 0.0,
      "forecast_uncertainty_pct": 0.0,
      "simulations": int(simulations),
      "distribution_bins": [],
    }
  returns = prices.pct_change().dropna()
  if len(returns) < 30:
    return {
      "ticker": ticker.upper(),
      "error": "Insufficient live market data for Monte Carlo",
      "var_95_pct": 0.0,
      "cvar_95_pct": 0.0,
      "current_price": float(prices.iloc[-1]) if len(prices) else 0.0,
      "forecast_uncertainty_pct": 0.0,
      "simulations": int(simulations),
      "distribution_bins": [],
    }

  returns_arr = returns.to_numpy(dtype=float)
  mu = float(np.mean(returns_arr))
  sigma = float(np.std(returns_arr, ddof=1))
  last_price = float(prices.iloc[-1]) if len(prices) else 100.0
  rng = np.random.default_rng(123)

  # Strict data-integrity: bootstrap real historical returns (no synthetic fallback series).
  block_size = 5
  num_blocks = int(np.ceil(days / block_size))
  max_start = max(1, len(returns_arr) - block_size + 1)
  block_starts = rng.integers(0, max_start, size=(simulations, num_blocks))
  shocks = np.empty((simulations, num_blocks * block_size), dtype=float)
  for b in range(num_blocks):
    starts = block_starts[:, b]
    for s in range(simulations):
      start_idx = int(starts[s])
      shocks[s, b * block_size:(b + 1) * block_size] = returns_arr[start_idx:start_idx + block_size]
  shocks = shocks[:, :days]
  paths = last_price * np.cumprod(1 + shocks, axis=1)
  final_prices = paths[:, -1]
  pnl_pct = (final_prices - last_price) / last_price * 100
  path_running_max = np.maximum.accumulate(paths, axis=1)
  path_drawdowns = (paths - path_running_max) / np.where(path_running_max == 0, 1, path_running_max) * 100
  path_mdd = np.min(path_drawdowns, axis=1)

  var_95 = float(np.percentile(pnl_pct, 5))
  cvar_95 = float(pnl_pct[pnl_pct <= var_95].mean())
  p25 = float(np.percentile(pnl_pct, 25))
  p50 = float(np.percentile(pnl_pct, 50))
  p75 = float(np.percentile(pnl_pct, 75))
  p95 = float(np.percentile(pnl_pct, 95))
  prob_loss_pct = float((pnl_pct <= 0).mean() * 100)
  prob_tail_loss_pct = float((pnl_pct <= var_95).mean() * 100)
  expected_return_pct = float(np.mean(pnl_pct))
  annualized_vol_pct = float(abs(sigma) * np.sqrt(252) * 100)
  worst_case_pct = float(np.min(pnl_pct))
  worst_case_price = float(np.min(final_prices))
  max_drawdown_worst_path_pct = float(np.min(path_mdd))
  warning = "Dữ liệu bất thường, cần kiểm tra lại nguồn cấp" if p95 > 50 else None

  hist_counts, hist_edges = np.histogram(pnl_pct, bins=20)
  distribution_bins = []
  for i in range(len(hist_counts)):
    distribution_bins.append(
      {
        "from": round(float(hist_edges[i]), 4),
        "to": round(float(hist_edges[i + 1]), 4),
        "count": int(hist_counts[i]),
      }
    )
  return {
    "ticker": ticker.upper(),
    "var_95_pct": round(var_95, 4),
    "cvar_95_pct": round(cvar_95, 4),
    "expected_return_pct": round(expected_return_pct, 4),
    "median_return_pct": round(p50, 4),
    "percentile_25_pct": round(p25, 4),
    "percentile_75_pct": round(p75, 4),
    "percentile_95_pct": round(p95, 4),
    "prob_loss_pct": round(prob_loss_pct, 4),
    "prob_tail_loss_pct": round(prob_tail_loss_pct, 4),
    "annualized_volatility_pct": round(annualized_vol_pct, 4),
    "worst_case_pct": round(worst_case_pct, 4),
    "worst_case_price": round(worst_case_price, 4),
    "max_drawdown_worst_path_pct": round(max_drawdown_worst_path_pct, 4),
    "warning": warning,
    "current_price": round(last_price, 4),
    "forecast_uncertainty_pct": round(abs(sigma) * np.sqrt(days) * 100, 4),
    "simulations": int(simulations),
    "distribution": "historical_block_bootstrap",
    "block_size_days": block_size,
    "distribution_bins": distribution_bins,
  }


def _risk_score_from_market_components(
  var95: float,
  cvar95: float,
  forecast_uncertainty_pct: float,
  probability_loss_pct: float,
  probability_tail_loss_pct: float,
  annualized_volatility_pct: float,
):
  var_component = float(np.clip(var95 * 4.2, 0, 32))
  cvar_component = float(np.clip(cvar95 * 2.6, 0, 24))
  uncertainty_component = float(np.clip(forecast_uncertainty_pct * 1.1, 0, 14))
  loss_prob_component = float(np.clip((probability_loss_pct / 100) * 18, 0, 18))
  tail_prob_component = float(np.clip((probability_tail_loss_pct / 100) * 6, 0, 6))
  vol_component = float(np.clip(annualized_volatility_pct * 0.15, 0, 6))
  total = float(np.clip(
    var_component + cvar_component + uncertainty_component + loss_prob_component + tail_prob_component + vol_component,
    0,
    100,
  ))
  return {
    "var_component": round(var_component, 4),
    "cvar_component": round(cvar_component, 4),
    "uncertainty_component": round(uncertainty_component, 4),
    "loss_probability_component": round(loss_prob_component, 4),
    "tail_loss_component": round(tail_prob_component, 4),
    "volatility_component": round(vol_component, 4),
    "total": round(total, 4),
  }


def zone1_market_risk_analysis(ticker: str, days: int = 30, simulations: int = 10000):
  ticker = ticker.upper()
  monte_carlo = monte_carlo_risk(ticker, days=days, simulations=simulations)
  if monte_carlo.get("error"):
    return {
      "ticker": ticker,
      "source": "error",
      "error": monte_carlo.get("error"),
      "zone1": {
        "var95": 0.0,
        "cvar95": 0.0,
        "forecast_uncertainty_pct": 0.0,
        "expected_return_pct": 0.0,
        "median_return_pct": 0.0,
        "percentile_95_pct": 0.0,
        "probability_loss_pct": 0.0,
        "probability_tail_loss_pct": 0.0,
        "annualized_volatility_pct": 0.0,
        "worst_case_pct": 0.0,
        "worst_case_price": 0.0,
        "max_drawdown_worst_path_pct": 0.0,
        "risk_score": 0.0,
        "warning": None,
        "model": "historical_block_bootstrap",
        "breakdown": _risk_score_from_market_components(0, 0, 0, 0, 0, 0),
      },
    }

  pred = predict_with_arima_garch_sentiment(ticker, horizon=7, model="arima-garch")
  forecast_uncertainty_pct = float(pred.get("forecast_uncertainty_pct") or monte_carlo.get("forecast_uncertainty_pct") or 0.0)

  var95 = abs(float(monte_carlo.get("var_95_pct") or 0.0))
  cvar95 = abs(float(monte_carlo.get("cvar_95_pct") or 0.0))
  expected_return_pct = float(monte_carlo.get("expected_return_pct") or 0.0)
  median_return_pct = float(monte_carlo.get("median_return_pct") or 0.0)
  percentile_95_pct = float(monte_carlo.get("percentile_95_pct") or 0.0)
  probability_loss_pct = abs(float(monte_carlo.get("prob_loss_pct") or 0.0))
  probability_tail_loss_pct = abs(float(monte_carlo.get("prob_tail_loss_pct") or 0.0))
  annualized_volatility_pct = abs(float(monte_carlo.get("annualized_volatility_pct") or 0.0))
  worst_case_pct = float(monte_carlo.get("worst_case_pct") or 0.0)
  worst_case_price = float(monte_carlo.get("worst_case_price") or 0.0)
  max_drawdown_worst_path_pct = abs(float(monte_carlo.get("max_drawdown_worst_path_pct") or 0.0))
  warning = monte_carlo.get("warning")
  model = str(monte_carlo.get("distribution") or "historical_block_bootstrap")

  breakdown = _risk_score_from_market_components(
    var95=var95,
    cvar95=cvar95,
    forecast_uncertainty_pct=forecast_uncertainty_pct,
    probability_loss_pct=probability_loss_pct,
    probability_tail_loss_pct=probability_tail_loss_pct,
    annualized_volatility_pct=annualized_volatility_pct,
  )

  return {
    "ticker": ticker,
    "source": "live",
    "zone1": {
      "var95": round(var95, 4),
      "cvar95": round(cvar95, 4),
      "forecast_uncertainty_pct": round(forecast_uncertainty_pct, 4),
      "expected_return_pct": round(expected_return_pct, 4),
      "median_return_pct": round(median_return_pct, 4),
      "percentile_95_pct": round(percentile_95_pct, 4),
      "probability_loss_pct": round(probability_loss_pct, 4),
      "probability_tail_loss_pct": round(probability_tail_loss_pct, 4),
      "annualized_volatility_pct": round(annualized_volatility_pct, 4),
      "worst_case_pct": round(worst_case_pct, 4),
      "worst_case_price": round(worst_case_price, 4),
      "max_drawdown_worst_path_pct": round(max_drawdown_worst_path_pct, 4),
      "risk_score": float(breakdown["total"]),
      "warning": warning if isinstance(warning, str) else None,
      "model": model,
      "breakdown": breakdown,
    },
  }


def stress_test_portfolio(tickers: List[str] | None = None):
  symbols = [t.upper() for t in (tickers or ["HPG", "CEO", "VCI"])]
  valid = []
  for s in symbols:
    prices = _load_prices_live_first(s, days=_days_from_ipo(s, min_days=1095)).dropna()
    if len(prices) < 60:
      continue
    returns = prices.pct_change().dropna()
    if len(returns) < 40:
      continue
    valid.append((s, float(prices.iloc[-1]), returns))
  if not valid:
    return {"tickers": symbols, "error": "No live market data from vnstock for stress testing"}

  total_value = sum(v[1] for v in valid)
  market_crash_loss = -0.20 * total_value
  # Approximate shock impact from annualized volatility sensitivity.
  rate_shock_loss = 0.0
  black_swan_loss = 0.0
  per_ticker = []
  for s, px, ret in valid:
    ann_vol = float(abs(ret.std()) * np.sqrt(252))
    worst_daily = float(ret.quantile(0.001))
    # +2% rate shock proxy: higher-vol names penalized more.
    rate_impact = -min(0.12, 0.04 + ann_vol * 0.08)
    rate_loss = rate_impact * px
    black_loss = worst_daily * px
    rate_shock_loss += rate_loss
    black_swan_loss += black_loss
    per_ticker.append({
      "ticker": s,
      "last_price": round(px, 4),
      "annualized_volatility_pct": round(ann_vol * 100, 4),
      "historical_worst_daily_pct": round(worst_daily * 100, 4),
      "rate_shock_loss": round(rate_loss, 4),
      "black_swan_loss": round(black_loss, 4),
    })

  scenario_values = {
    "market_crash_20pct": market_crash_loss,
    "rate_shock_plus_2pct": rate_shock_loss,
    "historical_black_swan": black_swan_loss,
  }
  worst_scenario_name = min(scenario_values, key=scenario_values.get)
  worst_scenario_loss = float(scenario_values[worst_scenario_name])
  worst_scenario_loss_pct = (abs(worst_scenario_loss) / total_value * 100) if total_value > 0 else 0.0
  return {
    "tickers": symbols,
    "source": "live",
    "portfolio_value_proxy": round(total_value, 4),
    "scenarios": {
      "market_crash_20pct": {"loss": round(market_crash_loss, 4), "loss_pct": round(abs(market_crash_loss) / total_value * 100, 4)},
      "rate_shock_plus_2pct": {"loss": round(rate_shock_loss, 4), "loss_pct": round(abs(rate_shock_loss) / total_value * 100, 4)},
      "historical_black_swan": {"loss": round(black_swan_loss, 4), "loss_pct": round(abs(black_swan_loss) / total_value * 100, 4)},
    },
    "worst_case": {
      "scenario": worst_scenario_name,
      "loss": round(worst_scenario_loss, 4),
      "loss_pct": round(worst_scenario_loss_pct, 4),
    },
    "per_ticker": per_ticker,
  }


def backtest_arima_strategy(ticker: str, start_date: str, end_date: str, hold_days: int = 7, model: ModelMode = "arima-garch"):
  symbol = ticker.upper()
  prices = _load_prices_live_first(symbol, days=_days_from_ipo(symbol, min_days=365)).dropna()
  if not prices.empty:
    prices = prices[prices.index.dayofweek < 5]
  if prices.empty:
    return {"total_return_pct": 0.0, "max_drawdown_pct": 0.0, "trades_count": 0, "error": "No live market data from vnstock for this ticker"}

  start = pd.to_datetime(start_date)
  end = pd.to_datetime(end_date)
  window = prices[(prices.index >= start) & (prices.index <= end)]
  if len(window) < 80:
    window = prices.tail(365)

  equity = [1.0]
  trades = 0
  round_trip_cost = 0.003  # Conservative bias: 0.3% per round trip.
  train_window = min(180, max(120, len(window)))
  refit_interval = max(15, hold_days * 3)
  cached_next_price: Optional[float] = None
  last_refit_i = -10**9
  i = 60
  while i < len(window) - hold_days:
    need_refit = cached_next_price is None or (i - last_refit_i) >= refit_interval
    hist = window.iloc[max(0, i - train_window):i]
    if need_refit:
      next_price, _, _ = _fit_price_model(hist, mode=model, require_volatility=False)
      cached_next_price = float(next_price)
      last_refit_i = i
    else:
      current = float(window.iloc[i])
      recent = hist.pct_change().dropna().tail(20)
      drift = float(recent.mean()) if len(recent) else 0.0
      next_price = max(1.0, float(current * (1 + drift)))
    current = float(window.iloc[i])
    predicted_return = (next_price - current) / current
    if predicted_return > 0:
      future = float(window.iloc[i + hold_days])
      realized = (future - current) / current
      opportunity_cost = 0.05 * (hold_days / 252.0)  # Approx annual opportunity cost 5%.
      realized_after_cost = realized - round_trip_cost - opportunity_cost
      equity.append(equity[-1] * (1 + realized_after_cost))
      trades += 1
      i += hold_days
      cached_next_price = None
    else:
      equity.append(equity[-1])
      i += 1

  eq = np.array(equity)
  total_return_pct = (eq[-1] - 1.0) * 100
  running_max = np.maximum.accumulate(eq)
  drawdowns = (eq - running_max) / running_max * 100
  max_dd = float(drawdowns.min()) if len(drawdowns) else 0.0
  if total_return_pct > 50:
    warning = "Dữ liệu bất thường, cần kiểm tra lại nguồn cấp"
  else:
    warning = None

  return {
    "total_return_pct": round(float(total_return_pct), 4),
    "max_drawdown_pct": round(float(abs(max_dd)), 4),
    "trades_count": int(trades),
    "model": model,
    "cost_model": {"round_trip_trading_cost_pct": 0.3, "opportunity_cost_annual_pct": 5.0},
    "warning": warning,
  }


def _fetch_usdvnd_series(start_date: str, end_date: str) -> pd.Series:
  url = (
    "https://api.exchangerate.host/timeframe"
    f"?start_date={start_date}&end_date={end_date}&source=USD&currencies=VND"
  )
  try:
    with httpx.Client(timeout=10.0) as client:
      resp = client.get(url)
      resp.raise_for_status()
      data = resp.json()
    quotes = data.get("quotes") or {}
    rows = []
    for d, q in quotes.items():
      if isinstance(q, dict) and "VND" in q:
        rows.append((pd.to_datetime(d), float(q["VND"])))
    if not rows:
      return pd.Series(dtype=float)
    frame = pd.DataFrame(rows, columns=["date", "value"]).dropna().sort_values("date")
    return pd.Series(frame["value"].to_numpy(), index=frame["date"])
  except Exception:
    return pd.Series(dtype=float)


def _fetch_vn_interest_rate_series() -> pd.Series:
  # WorldBank lending rate (%), annual frequency.
  url = "https://api.worldbank.org/v2/country/VNM/indicator/FR.INR.LEND?format=json&per_page=200"
  try:
    with httpx.Client(timeout=10.0) as client:
      resp = client.get(url)
      resp.raise_for_status()
      payload = resp.json()
    values = payload[1] if isinstance(payload, list) and len(payload) > 1 else []
    rows = []
    for item in values:
      value = item.get("value")
      year = item.get("date")
      if value is None or not year:
        continue
      rows.append((pd.to_datetime(f"{year}-01-01"), float(value)))
    if not rows:
      return pd.Series(dtype=float)
    frame = pd.DataFrame(rows, columns=["date", "value"]).dropna().sort_values("date")
    return pd.Series(frame["value"].to_numpy(), index=frame["date"])
  except Exception:
    return pd.Series(dtype=float)


def econometric_forecasting_insights(ticker: str):
  symbol = ticker.upper()
  hist_days = _days_from_ipo(symbol, min_days=2000)
  prices = _load_prices_live_first(symbol, days=hist_days).dropna()
  if len(prices) < 250:
    return {"ticker": symbol, "error": "Insufficient live history for econometric analysis"}

  closes = prices.astype(float)
  start_date = str(pd.to_datetime(closes.index.min()).date())
  end_date = str(pd.to_datetime(closes.index.max()).date())

  try:
    adf_stat, adf_pvalue, _, _, critical_values, _ = adfuller(closes.values, autolag="AIC")
    adf_out = {
      "adf_stat": round(float(adf_stat), 6),
      "p_value": round(float(adf_pvalue), 6),
      "is_stationary_5pct": bool(adf_pvalue < 0.05),
      "critical_values": {k: round(float(v), 6) for k, v in critical_values.items()},
    }
  except Exception:
    adf_out = {
      "adf_stat": 0.0,
      "p_value": 1.0,
      "is_stationary_5pct": False,
      "critical_values": {},
    }

  eval_window = min(60, max(20, len(closes) // 20))
  preds: List[float] = []
  actuals: List[float] = []
  # Keep ARIMA error metrics computationally bounded for interactive dashboard usage.
  step = max(1, eval_window // 24)
  eval_indices = list(range(len(closes) - eval_window, len(closes) - 1, step))[-24:]
  for idx in eval_indices:
    hist = closes.iloc[max(0, idx - 220):idx]
    if len(hist) < 60:
      continue
    try:
      pred, _, _ = _fit_price_model(hist, mode="arima-garch", require_volatility=False)
      preds.append(float(pred))
      actuals.append(float(closes.iloc[idx + 1]))
    except Exception:
      continue

  if preds and actuals:
    pred_arr = np.array(preds, dtype=float)
    act_arr = np.array(actuals, dtype=float)
    rmse = float(np.sqrt(np.mean((act_arr - pred_arr) ** 2)))
    non_zero = np.where(act_arr != 0, act_arr, np.nan)
    mape = float(np.nanmean(np.abs((act_arr - pred_arr) / non_zero)) * 100)
  else:
    rmse = 0.0
    mape = 0.0

  stock_returns = closes.pct_change().dropna().rename("stock_ret")
  vnindex_prices = _load_prices_live_first("VNINDEX", days=hist_days).dropna().astype(float)
  vnindex_ret = vnindex_prices.pct_change().dropna().rename("vnindex_ret")

  fx_series = _fetch_usdvnd_series(start_date, end_date)
  fx_ret = fx_series.pct_change().dropna().rename("fx_ret")

  interest_series = _fetch_vn_interest_rate_series()
  interest_daily = interest_series.reindex(pd.to_datetime(stock_returns.index).normalize(), method="ffill")
  interest_daily.index = stock_returns.index
  interest_chg = interest_daily.diff().dropna().rename("interest_chg")

  reg_df = pd.concat([stock_returns, vnindex_ret, fx_ret, interest_chg], axis=1).dropna()
  if len(reg_df) < 60:
    return {
      "ticker": symbol,
      "error": "Không đủ dữ liệu vĩ mô thực để ước lượng OLS",
      "adf": adf_out,
      "metrics": {"mape_pct": round(mape, 4), "rmse": round(rmse, 4), "samples": len(actuals)},
    }

  X = sm.add_constant(reg_df[["vnindex_ret", "fx_ret", "interest_chg"]])
  y = reg_df["stock_ret"]
  ols = sm.OLS(y, X).fit()
  return {
    "ticker": symbol,
    "source": "live",
    "training_start_date": start_date,
    "training_end_date": end_date,
    "training_samples": int(len(closes)),
    "adf": adf_out,
    "metrics": {
      "mape_pct": round(mape, 4),
      "rmse": round(rmse, 4),
      "samples": len(actuals),
    },
    "ols": {
      "r_squared": round(float(ols.rsquared), 6),
      "adj_r_squared": round(float(ols.rsquared_adj), 6),
      "n_obs": int(ols.nobs),
      "coefficients": {
        "intercept": round(float(ols.params.get("const", 0.0)), 8),
        "vnindex_ret_beta": round(float(ols.params.get("vnindex_ret", 0.0)), 8),
        "fx_ret_beta": round(float(ols.params.get("fx_ret", 0.0)), 8),
        "interest_chg_beta": round(float(ols.params.get("interest_chg", 0.0)), 8),
      },
      "p_values": {
        "intercept": round(float(ols.pvalues.get("const", 1.0)), 8),
        "vnindex_ret_beta": round(float(ols.pvalues.get("vnindex_ret", 1.0)), 8),
        "fx_ret_beta": round(float(ols.pvalues.get("fx_ret", 1.0)), 8),
        "interest_chg_beta": round(float(ols.pvalues.get("interest_chg", 1.0)), 8),
      },
    },
  }


def realtime_alpha_signal(ticker: str, model: ModelMode = "arima-garch"):
  pred = predict_with_arima_garch_sentiment(ticker, horizon=7, model=model)
  # Trường hợp thiếu dữ liệu thị trường (ví dụ vnstock trả lỗi) thì
  # predict_with_arima_garch_sentiment sẽ trả về dict KHÔNG có khóa
  # "last_actual_close" và "forecast" rỗng. Khi đó ta không nên raise 500,
  # mà trả về tín hiệu phòng thủ với alpha = 0.
  if "last_actual_close" not in pred or not pred.get("forecast"):
    return {
      "ticker": ticker.upper(),
      "label": "DEFENSIVE",
      "model": pred.get("model", "ARIMA-GARCH + Sentiment"),
      "expected_alpha_pct": 0.0,
      "confidence": 0.0,
      "sentiment_score": float(pred.get("sentiment_score", 0.0)),
      "updated_at": datetime.now(timezone.utc).isoformat(),
      "error": pred.get("error"),
    }

  current = float(pred.get("last_actual_close", 0.0))
  next_value = float(pred["forecast"][0]["value"]) if pred.get("forecast") else current
  expected_alpha_pct = ((next_value - current) / current) * 100 if current > 0 else 0.0
  confidence = max(0.0, 100 - float(pred["forecast_uncertainty_pct"]) * 3)
  label = "ALPHA+" if expected_alpha_pct > 0 else "DEFENSIVE"
  return {
    "ticker": ticker.upper(),
    "label": label,
    "model": pred["model"],
    "expected_alpha_pct": round(float(expected_alpha_pct), 4),
    "confidence": round(float(min(confidence, 100.0)), 2),
    "sentiment_score": pred["sentiment_score"],
    "updated_at": datetime.now(timezone.utc).isoformat(),
  }
