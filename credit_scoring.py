import math
import os
from datetime import datetime, timezone
from typing import Any, Dict, List

import httpx
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from db import get_supabase_client

try:
  from arch import arch_model
except Exception:
  arch_model = None

# Thư mục chứa dataset: đặt file CSV/Excel tại đây hoặc set env CREDIT_DATASET_PATH
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_DATASET_DIR = os.path.join(_BASE_DIR, "data")
_DEFAULT_CSV = os.path.join(_DEFAULT_DATASET_DIR, "credit_dataset.csv")
_DEFAULT_XLSX = os.path.join(_DEFAULT_DATASET_DIR, "credit_dataset.xlsx")
# Home Credit: đọc application_train.csv từ data/ hoặc từ thư mục python-api/ (cùng cấp main.py)
_APPLICATION_TRAIN_CSV = os.path.join(_DEFAULT_DATASET_DIR, "application_train.csv")
_APPLICATION_TRAIN_CSV_FALLBACK = os.path.join(_BASE_DIR, "application_train.csv")

# Ánh xạ tên cột dataset của bạn -> tên chuẩn (income, age, overdue_history, default_flag)
# Hỗ trợ cả Home Credit: application_train (AMT_INCOME_TOTAL, DAYS_BIRTH, TARGET)
_INCOME_KEYS = [
  "income", "monthly_income", "annual_income", "salary", "net_income", "thu_nhap", "luong",
  "AMT_INCOME_TOTAL", "amt_income_total",
]
_AGE_KEYS = [
  "age", "customer_age", "tuoi", "do_tuoi",
  "DAYS_BIRTH", "days_birth",  # Home Credit: số ngày âm -> tuổi = -DAYS_BIRTH/365
]
_OVERDUE_KEYS = [
  "overdue_history", "overdue_count", "late_payment_count", "npl_history",
  "overdue_days", "days_past_due", "no_qua_han", "so_lan_qua_han",
  "CREDIT_DAY_OVERDUE", "credit_day_overdue", "AMT_CREDIT_MAX_OVERDUE", "amt_credit_max_overdue",
]
_TARGET_KEYS = [
  "default_flag", "is_default", "defaulted", "target", "bad", "y", "TARGET",
  "overdue_90d",  # Nếu có cột overdue_90d: 1 = vỡ nợ, 0 = tốt
]

IPO_DATE_BY_TICKER = {
  "VIC": "2007-09-19",
  "HPG": "2007-11-15",
  "VCI": "2017-11-10",
  "CEO": "2014-10-29",
}


def _json_safe_float(x: Any) -> Any:
  """Thay inf/nan bằng None để JSON serialize được."""
  if isinstance(x, (int, float)):
    if math.isfinite(x):
      return x
    return None
  if isinstance(x, dict):
    return {k: _json_safe_float(v) for k, v in x.items()}
  if isinstance(x, (list, tuple)):
    return [_json_safe_float(v) for v in x]
  return x


def _days_from_ipo(ticker: str, min_days: int = 365) -> int:
  ipo = IPO_DATE_BY_TICKER.get(ticker.upper())
  if not ipo:
    return max(3650, min_days)
  try:
    delta = (datetime.now(timezone.utc).date() - pd.to_datetime(ipo).date()).days
    return max(min_days, int(delta) + 30)
  except Exception:
    return max(3650, min_days)


def _load_price_history(ticker: str, min_days: int = 2000) -> pd.Series:
  days = _days_from_ipo(ticker.upper(), min_days=min_days)
  api_base = "http://localhost:3001"
  query = f"days={days}&full_history=1"
  try:
    with httpx.Client(timeout=30.0) as client:
      resp = client.get(f"{api_base}/api/stocks/{ticker.upper()}?{query}")
      resp.raise_for_status()
      rows = resp.json()
    if not isinstance(rows, list) or len(rows) < 200:
      return pd.Series(dtype=float)
    frame = pd.DataFrame(rows)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    if "adjusted_close" in frame.columns:
      frame["close_eff"] = pd.to_numeric(frame["adjusted_close"], errors="coerce")
    else:
      frame["close_eff"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = frame.dropna(subset=["timestamp", "close_eff"]).sort_values("timestamp")
    return pd.Series(frame["close_eff"].to_numpy(), index=frame["timestamp"])
  except Exception:
    return pd.Series(dtype=float)


def _to_score_from_pd(pd_prob: float) -> float:
  # Linear mapping to standard financial range [300, 850].
  return float(np.clip(850.0 - pd_prob * 550.0, 300.0, 850.0))


def _segment_from_score(score: float) -> str:
  if score >= 700:
    return "Low Risk"
  if score >= 580:
    return "Medium Risk"
  return "High Risk"


def _first_number(row: dict, keys: List[str]) -> float | None:
  for key in keys:
    value = row.get(key)
    if value is None:
      continue
    try:
      num = float(value)
      if np.isfinite(num):
        return num
    except Exception:
      continue
  return None


def _find_column(df: pd.DataFrame, candidates: List[str]) -> str | None:
  """Tìm tên cột thực tế trong DataFrame (không phân biệt hoa thường)."""
  cols_lower = {str(c).strip().lower(): c for c in df.columns}
  for key in candidates:
    k = str(key).strip().lower()
    if k in cols_lower:
      return cols_lower[k]
    for col_lower, col_orig in cols_lower.items():
      if k in col_lower or col_lower in k:
        return col_orig
  return None


def _normalize_default_flag(value: object) -> int:
  """Chuyển giá trị bất kỳ thành 0 (tốt) hoặc 1 (xấu/vỡ nợ)."""
  if value is None:
    return 0
  if isinstance(value, bool):
    return 1 if value else 0
  if isinstance(value, (int, float)):
    return 1 if float(value) > 0 else 0
  text = str(value).strip().lower()
  if text in ("1", "yes", "y", "true", "bad", "default", "xấu", "vỡ nợ"):
    return 1
  return 0


def _read_and_normalize_credit_file(path: str) -> pd.DataFrame:
  """Đọc một file CSV/Excel và chuẩn hóa về income, age, overdue_history, default_flag. Trả về DataFrame rỗng nếu lỗi hoặc thiếu cột."""
  try:
    if path.lower().endswith(".xlsx") or path.lower().endswith(".xls"):
      try:
        df = pd.read_excel(path)
      except Exception:
        df = pd.read_excel(path, engine="openpyxl")
    else:
      df = pd.read_csv(path)
  except Exception:
    return pd.DataFrame()
  if df.empty or len(df) < 100:
    return pd.DataFrame()

  col_income = _find_column(df, _INCOME_KEYS)
  col_age = _find_column(df, _AGE_KEYS)
  col_overdue = _find_column(df, _OVERDUE_KEYS)
  col_target = _find_column(df, _TARGET_KEYS)
  if not col_income or not col_age:
    return pd.DataFrame()
  if col_target:
    default_series = df[col_target].apply(_normalize_default_flag)
  elif col_overdue:
    overdue_num = pd.to_numeric(df[col_overdue], errors="coerce").fillna(0)
    default_series = (overdue_num > 0).astype(int)
  else:
    return pd.DataFrame()

  income_num = pd.to_numeric(df[col_income], errors="coerce")
  age_num = pd.to_numeric(df[col_age], errors="coerce")
  if col_age and "days_birth" in str(col_age).lower():
    age_num = (-age_num / 365.25).clip(lower=18.0, upper=100.0)
  overdue_num = pd.to_numeric(df[col_overdue], errors="coerce").fillna(0) if col_overdue else pd.Series(0.0, index=df.index)

  out = pd.DataFrame({
    "income": income_num,
    "age": age_num,
    "overdue_history": overdue_num.clip(lower=0),
    "default_flag": default_series,
  })
  out = out.dropna(subset=["income", "age", "default_flag"])
  out = out[(out["income"] > 0) & (out["age"] > 0)]
  if len(out) < 100 or out["default_flag"].nunique() < 2:
    return pd.DataFrame()
  return out.reset_index(drop=True)


def _load_credit_dataset_from_file() -> pd.DataFrame:
  """
  Đọc bộ dataset từ file CSV hoặc Excel (đúng yêu cầu bài toán).
  Real-time: mỗi request đều đọc file mới từ disk, không cache.
  Thứ tự ưu tiên:
  1. CREDIT_DATASET_PATH (env)
  2. data/credit_dataset.csv
  3. data/credit_dataset.xlsx
  4. data/application_train.csv  ← nếu bạn bỏ file này vào data/ thì tự đọc (Home Credit)
  """
  path = os.getenv("CREDIT_DATASET_PATH", "").strip()
  if path and os.path.isfile(path):
    out = _read_and_normalize_credit_file(path)
    if not out.empty:
      return out
  # Ưu tiên application_train (Home Credit, 300k+ dòng) để Zone 2 có dữ liệu
  for candidate in [_APPLICATION_TRAIN_CSV, _APPLICATION_TRAIN_CSV_FALLBACK, _DEFAULT_CSV, _DEFAULT_XLSX]:
    if os.path.isfile(candidate):
      out = _read_and_normalize_credit_file(candidate)
      if not out.empty:
        return out
  return pd.DataFrame()


def _load_credit_profile_rows(ticker: str) -> pd.DataFrame:
  # Bước 1: Ưu tiên đọc từ file dataset của bạn (đúng yêu cầu bài toán)
  file_df = _load_credit_dataset_from_file()
  if not file_df.empty:
    return file_df

  # Bước 2: Fallback Supabase nếu không có file
  supabase = get_supabase_client()
  if not supabase:
    return pd.DataFrame()
  rows: List[dict] = []
  try:
    response = (
      supabase
      .table("credit_scoring")
      .select("*")
      .eq("ticker", ticker.upper())
      .limit(4000)
      .execute()
    )
    rows = response.data or []
  except Exception:
    rows = []
  if not rows:
    return pd.DataFrame()

  normalized: List[dict] = []
  for row in rows:
    income = _first_number(row, _INCOME_KEYS)
    age = _first_number(row, _AGE_KEYS)
    overdue = _first_number(row, _OVERDUE_KEYS)
    if overdue is None:
      overdue_days = _first_number(row, ["overdue_days", "days_past_due"])
      if overdue_days is not None:
        overdue = max(0.0, overdue_days / 30.0)

    default_raw = next((row.get(k) for k in _TARGET_KEYS if row.get(k) is not None), None)
    default_flag: int | None = None
    if default_raw is not None:
      default_flag = _normalize_default_flag(default_raw)

    if income is None or age is None or overdue is None or default_flag is None:
      continue
    if income <= 0 or age <= 0:
      continue
    normalized.append(
      {
        "income": float(income),
        "age": float(age),
        "overdue_history": float(max(0.0, overdue)),
        "default_flag": int(default_flag),
      }
    )
  if not normalized:
    return pd.DataFrame()
  frame = pd.DataFrame(normalized).dropna()
  if frame.empty:
    return pd.DataFrame()
  return frame


def _woe_iv_for_variable(df: pd.DataFrame, variable: str, target: str, bins: int = 5) -> Dict[str, object]:
  series = pd.to_numeric(df[variable], errors="coerce")
  target_series = pd.to_numeric(df[target], errors="coerce")
  work = pd.DataFrame({variable: series, target: target_series}).dropna()
  if work.empty:
    return {"variable": variable, "iv": 0.0, "bins": []}

  try:
    work["bucket"] = pd.qcut(work[variable], q=min(bins, max(2, work[variable].nunique())), duplicates="drop")
  except Exception:
    work["bucket"] = pd.cut(work[variable], bins=min(bins, max(2, work[variable].nunique())), duplicates="drop")

  grouped = work.groupby("bucket", observed=False)
  total_good = float((work[target] == 0).sum())
  total_bad = float((work[target] == 1).sum())
  eps = 1e-6

  rows = []
  iv_total = 0.0
  for bucket, g in grouped:
    bad = float((g[target] == 1).sum())
    good = float((g[target] == 0).sum())
    dist_bad = max(bad / max(total_bad, eps), eps)
    dist_good = max(good / max(total_good, eps), eps)
    woe = float(np.log(dist_bad / dist_good))
    iv_bin = float((dist_bad - dist_good) * woe)
    iv_total += iv_bin
    rows.append(
      {
        "bin": str(bucket),
        "count": int(len(g)),
        "default_rate": round(float(bad / max(len(g), 1)), 6),
        "woe": round(woe, 6),
        "iv_bin": round(iv_bin, 6),
      }
    )
  return {"variable": variable, "iv": round(float(iv_total), 6), "bins": rows}


# Giới hạn mẫu để API phản hồi trong ~15s (dataset 100k+ dòng sẽ lấy mẫu stratified)
_CREDIT_SAMPLE_MAX = 25000


def credit_risk_full_analysis(ticker: str) -> Dict[str, object]:
  symbol = ticker.upper()
  profiles = _load_credit_profile_rows(symbol)
  if profiles.empty:
    return {
      "ticker": symbol,
      "error": "Không có dữ liệu credit profile thực (income, age, overdue_history, default_flag)",
    }
  if len(profiles) < 160 or profiles["default_flag"].nunique() < 2:
    return {
      "ticker": symbol,
      "error": "Không đủ mẫu để huấn luyện Logistic Regression cho default_flag",
    }

  if len(profiles) > _CREDIT_SAMPLE_MAX:
    profiles = profiles.sample(n=_CREDIT_SAMPLE_MAX, random_state=42).reset_index(drop=True)

  feature_cols = ["income", "age", "overdue_history"]
  woe_iv = [_woe_iv_for_variable(profiles, col, "default_flag") for col in feature_cols]
  iv_ranked = sorted(woe_iv, key=lambda x: float(x.get("iv", 0.0)), reverse=True)
  iv_selected = [x for x in iv_ranked if float(x.get("iv", 0.0)) > 0.1]

  X = profiles[feature_cols].copy()
  y = profiles["default_flag"].astype(int).copy()
  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

  logit_model = sm.Logit(y_train, sm.add_constant(X_train, has_constant="add")).fit(disp=False)
  pvals = {k: float(v) for k, v in logit_model.pvalues.to_dict().items() if k != "const"}
  selected_features = [f for f in feature_cols if pvals.get(f, 1.0) <= 0.05]
  if not selected_features:
    selected_features = [min(pvals, key=pvals.get)] if pvals else feature_cols[:]

  model = LogisticRegression(max_iter=2000, class_weight="balanced")
  model.fit(X_train[selected_features], y_train)
  y_proba_test = model.predict_proba(X_test[selected_features])[:, 1]
  y_pred_test = (y_proba_test >= 0.5).astype(int)

  auc = float(roc_auc_score(y_test, y_proba_test))
  gini = float(2 * auc - 1)
  tn, fp, fn, tp = confusion_matrix(y_test, y_pred_test, labels=[0, 1]).ravel()
  recall_bad = float(recall_score(y_test, y_pred_test, pos_label=1))
  accuracy = float(accuracy_score(y_test, y_pred_test))
  f1 = float(f1_score(y_test, y_pred_test, pos_label=1, zero_division=0))
  fpr, tpr, thresholds = roc_curve(y_test, y_proba_test)
  roc_points = []
  for i in range(len(fpr)):
    t = float(thresholds[i]) if i < len(thresholds) else 0.0
    if not math.isfinite(t):
      t = None
    else:
      t = round(t, 6)
    roc_points.append({
      "fpr": round(float(fpr[i]), 6),
      "tpr": round(float(tpr[i]), 6),
      "threshold": t,
    })

  # Inference on most recent profile and portfolio-level distribution.
  latest = profiles.iloc[-1]
  latest_prob = float(model.predict_proba(pd.DataFrame([latest[selected_features].to_dict()]))[0, 1])
  latest_score = _to_score_from_pd(latest_prob)
  latest_segment = _segment_from_score(latest_score)
  annual_income = float(latest["income"]) if float(latest["income"]) > 1e9 else float(latest["income"]) * 12
  limit_factor = 0.35 if latest_segment == "Low Risk" else (0.2 if latest_segment == "Medium Risk" else 0.08)
  suggested_limit = float(max(0.0, annual_income * limit_factor))
  decision = "Phê duyệt" if latest_score >= 620 and latest_prob <= 0.35 else "Từ chối"

  all_probs = model.predict_proba(profiles[selected_features])[:, 1]
  all_scores = np.array([_to_score_from_pd(float(p)) for p in all_probs], dtype=float)
  segment_counts = {
    "Low Risk": int(np.sum(all_scores >= 700)),
    "Medium Risk": int(np.sum((all_scores >= 580) & (all_scores < 700))),
    "High Risk": int(np.sum(all_scores < 580)),
  }

  out = {
    "ticker": symbol,
    "source": "live",
    "profiles_count": int(len(profiles)),
    "target_default_ratio_pct": round(float(y.mean() * 100), 4),
    "woe_iv": {
      "variables": iv_ranked,
      "selected_iv_gt_0_1": [{"variable": x["variable"], "iv": x["iv"]} for x in iv_selected],
    },
    "logistic_regression": {
      "candidate_features": feature_cols,
      "selected_features": selected_features,
      "p_values": {k: round(float(v), 8) for k, v in pvals.items()},
      "coefficients": {selected_features[i]: round(float(model.coef_[0][i]), 8) for i in range(len(selected_features))},
      "intercept": round(float(model.intercept_[0]), 8),
    },
    "scorecard": {
      "score_range": [300, 850],
      "latest_probability": round(latest_prob, 6),
      "latest_credit_score": round(latest_score, 4),
      "latest_segment": latest_segment,
      "segment_distribution": segment_counts,
    },
    "model_evaluation": {
      "roc_auc": round(auc, 6),
      "gini": round(gini, 6),
      "gini_target_passed": bool(gini > 0.4),
      "accuracy": round(accuracy, 6),
      "recall_bad": round(recall_bad, 6),
      "f1": round(f1, 6),
      "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
      "roc_curve": roc_points,
    },
    "decision_logic": {
      "decision": decision,
      "suggested_credit_limit": round(suggested_limit, 4),
      "limit_currency": "VND",
      "rules": {
        "approve_min_score": 620,
        "approve_max_pd": 0.35,
      },
    },
  }
  return _json_safe_float(out)


def _forecast_garch_volatility_pct(prices: pd.Series) -> float:
  returns = prices.pct_change().dropna() * 100
  if len(returns) < 120:
    return float(abs(returns.std()) * np.sqrt(252)) if len(returns) else 0.0
  if arch_model is None:
    return float(abs(returns.std()) * np.sqrt(252))
  try:
    fit = arch_model(returns, vol="Garch", p=1, q=1, mean="Constant", dist="normal").fit(disp="off")
    variance = float(fit.forecast(horizon=1).variance.iloc[-1, 0])
    daily_sigma_pct = max(np.sqrt(max(variance, 1e-8)), 0.01)
    return float(daily_sigma_pct * np.sqrt(252))
  except Exception:
    return float(abs(returns.std()) * np.sqrt(252))


def credit_expected_loss_analysis(ticker: str, ead: float | None = None):
  symbol = ticker.upper()
  prices = _load_price_history(symbol, min_days=2000).dropna()
  if len(prices) < 300:
    return {"ticker": symbol, "error": "Insufficient live history for credit risk analysis"}

  credit_analysis = credit_risk_full_analysis(symbol)
  if credit_analysis.get("error"):
    # Fallback to market-derived PD only when profile table is unavailable.
    returns = prices.pct_change().dropna()
    frame = pd.DataFrame(index=returns.index)
    frame["ret_1d"] = returns
    frame["vol_20"] = returns.rolling(20).std()
    frame["downside_freq_20"] = returns.rolling(20).apply(lambda x: float((x < 0).mean()), raw=True)
    frame["momentum_20"] = prices.pct_change(20).reindex(frame.index)
    future_min_20 = prices.shift(-1).rolling(20).min()
    frame["default_event"] = ((future_min_20.reindex(frame.index) / prices.reindex(frame.index)) - 1.0 <= -0.15).astype(int)
    frame = frame.dropna()
    if len(frame) < 180 or frame["default_event"].nunique() < 2:
      return {"ticker": symbol, "error": "Không đủ dữ liệu profile/default_flag hoặc dữ liệu thị trường để tính EL"}
    features = ["ret_1d", "vol_20", "downside_freq_20", "momentum_20"]
    model = LogisticRegression(max_iter=2000, class_weight="balanced")
    model.fit(frame[features].to_numpy(), frame["default_event"].to_numpy())
    pd_prob = float(model.predict_proba(frame[features].tail(1).to_numpy())[0, 1])
  else:
    pd_prob = float((credit_analysis.get("scorecard") or {}).get("latest_probability") or 0.0)

  latest_price = float(prices.iloc[-1])
  ead_value = float(ead) if ead is not None and ead > 0 else latest_price
  garch_vol_annual_pct = _forecast_garch_volatility_pct(prices)
  lgd = float(np.clip(0.45 + (garch_vol_annual_pct / 100) * 0.6, 0.45, 0.85))
  expected_loss = float(pd_prob * lgd * ead_value)
  risk_score = float(np.clip(pd_prob * 100 * 0.55 + lgd * 100 * 0.45, 0, 100))

  out = {
    "ticker": symbol,
    "source": "live",
    "pd": round(pd_prob, 6),
    "lgd": round(lgd, 6),
    "ead": round(ead_value, 4),
    "expected_loss": round(expected_loss, 4),
    "risk_score": round(risk_score, 4),
    "garch_annual_volatility_pct": round(garch_vol_annual_pct, 4),
    "logistic_features": ["income", "age", "overdue_history"],
    "note": "PD ưu tiên lấy từ mô hình default_flag profile; fallback sang market-derived PD khi thiếu dữ liệu profile.",
  }
  return _json_safe_float(out)


def calibrate_credit_scores(rows: List[Dict[str, float]], market_volatility_pct: float, sentiment_score: float) -> Dict[str, float]:
  if not rows:
    return {"avg_credit_score": 0.0, "default_ratio_pct": 0.0, "risk_score": 0.0}

  scores = np.array([float(r.get("credit_score", r.get("score", 0.0)) or 0.0) for r in rows], dtype=float)
  scores = np.clip(scores, 300, 900)
  default_ratios = np.array([float(r.get("default_ratio_pct", r.get("default_ratio", 0.0)) or 0.0) for r in rows], dtype=float)
  default_ratios = np.clip(default_ratios, 0, 100)

  vol_penalty = max(0.0, (market_volatility_pct - 25.0) * 0.35)
  macro_penalty = 0.0
  if sentiment_score < 0:
    macro_penalty = 2.0 + min(abs(sentiment_score) * 0.35, 1.5)

  calibrated_avg_score = float(np.clip(scores.mean() - vol_penalty * 4 - macro_penalty * 3, 300, 900))
  calibrated_default_ratio = float(np.clip(default_ratios.mean() + vol_penalty * 0.2 + macro_penalty * 0.3, 0, 100))
  risk_score = float(np.clip(calibrated_default_ratio * 1.8 + max(0.0, 650 - calibrated_avg_score) * 0.12, 0, 100))

  return {
    "avg_credit_score": round(calibrated_avg_score, 4),
    "default_ratio_pct": round(calibrated_default_ratio, 4),
    "risk_score": round(risk_score, 4),
    "market_volatility_pct": round(float(market_volatility_pct), 4),
    "macro_sentiment_score": round(float(sentiment_score), 4),
  }
