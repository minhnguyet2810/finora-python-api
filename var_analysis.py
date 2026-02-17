"""
Chủ đề 4: Phân tích và đo lường rủi ro thị trường (VaR/CVaR) từ dataset Topic_4_VaR*.csv
- Topic_4_VaR.csv: chuỗi giá 1 tài sản
- Topic_4_VaR_portfolio.csv: danh mục nhiều tài sản (giả định có cột 'time','symbol','close','weight' hoặc chỉ close theo danh mục)
"""

import os
from typing import Any, Dict

import numpy as np
import pandas as pd

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _json_safe(x: Any) -> Any:
  if isinstance(x, (int, float)):
    return float(x)
  if isinstance(x, dict):
    return {k: _json_safe(v) for k, v in x.items()}
  if isinstance(x, (list, tuple)):
    return [_json_safe(v) for v in x]
  return x


def _load_single_asset() -> pd.Series:
  path = os.path.join(_BASE_DIR, "Topic_4_VaR.csv")
  if not os.path.isfile(path):
    return pd.Series(dtype=float)
  df = pd.read_csv(path)
  if "time" in df.columns:
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.sort_values("time")
  close_col = "close" if "close" in df.columns else df.columns[-2]
  prices = pd.to_numeric(df[close_col], errors="coerce").dropna()
  return prices


def _load_portfolio() -> pd.Series:
  path = os.path.join(_BASE_DIR, "Topic_4_VaR_portfolio.csv")
  if not os.path.isfile(path):
    return pd.Series(dtype=float)
  df = pd.read_csv(path)
  if "time" in df.columns:
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.sort_values("time")
  # Nếu có cột NAV hoặc portfolio_value thì dùng trực tiếp.
  for col in ["nav", "portfolio_value", "value"]:
    if col in df.columns:
      return pd.to_numeric(df[col], errors="coerce").dropna()
  # Nếu có từng mã + weight: pivot theo symbol và kết hợp.
  if {"symbol", "close", "weight"}.issubset(df.columns):
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
    wide = df.pivot_table(index="time", columns="symbol", values="close")
    weights = df.groupby("symbol")["weight"].mean()
    weights = weights.reindex(wide.columns).fillna(0)
    port = (wide * weights).sum(axis=1)
    return port.dropna()
  # Fallback: nếu chỉ có 1 cột close thì coi như danh mục 1 tài sản.
  if "close" in df.columns:
    return pd.to_numeric(df["close"], errors="coerce").dropna()
  return pd.Series(dtype=float)


def _var_cvar_from_prices(prices: pd.Series, alpha: float = 0.95) -> Dict[str, float]:
  prices = prices.dropna()
  if len(prices) < 100:
    return {}
  returns = np.log(prices / prices.shift(1)).dropna()
  q = 1.0 - alpha
  sorted_ret = np.sort(returns.values)
  idx = int(max(0, q * len(sorted_ret) - 1))
  var = -sorted_ret[idx]
  cvar = -sorted_ret[: idx + 1].mean()
  return {
    "alpha": alpha,
    "var_1d": float(var),
    "cvar_1d": float(cvar),
    "mean_return": float(returns.mean()),
    "volatility": float(returns.std()),
  }


def topic4_var_analysis() -> Dict[str, Any]:
  """Trả về VaR/CVaR cho single asset và portfolio từ Topic_4_VaR*.csv."""
  single = _load_single_asset()
  portfolio = _load_portfolio()

  single_stats = _var_cvar_from_prices(single)
  portfolio_stats = _var_cvar_from_prices(portfolio)

  if not single_stats and not portfolio_stats:
    return {
      "error": "Không đọc được dữ liệu Topic_4_VaR*.csv. Kiểm tra định dạng file.",
    }

  out = {
    "source": "topic4_files",
    "single_asset": {
      "points": int(len(single)),
      "symbol": "VNM" if not single.empty and "symbol" in getattr(single, "name", [""])[0] else None,
      **single_stats,
    } if len(single) else {},
    "portfolio": {
      "points": int(len(portfolio)),
      **portfolio_stats,
    } if len(portfolio) else {},
  }
  return _json_safe(out)

