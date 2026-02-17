"""
Chủ đề 3: Phân tích rủi ro tuân thủ & khung phát hiện hành vi rửa tiền (AML)
Sử dụng cùng dataset giao dịch thanh toán `fraud_transactions.csv` (nhãn `fraud` ~ is_laundering).
Tập trung vào:
- KRIs AML
- Bộ luật rule-based đơn giản
- Thống kê số giao dịch nghi ngờ & tỷ lệ laundering trong từng nhóm
"""

import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from fraud_detection import _read_fraud_csv  # type: ignore

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.join(_BASE_DIR, "data")
_AML_CANDIDATES = [
  os.path.join(_DATA_DIR, "fraud_transactions.csv"),
  os.path.join(_DATA_DIR, "aml_transactions.csv"),
  os.path.join(_BASE_DIR, "fraud_transactions.csv"),
]


def _json_safe(x: Any) -> Any:
  if isinstance(x, (int, float)):
    if np.isfinite(x):
      return float(x)
    return None
  if isinstance(x, dict):
    return {k: _json_safe(v) for k, v in x.items()}
  if isinstance(x, (list, tuple)):
    return [_json_safe(v) for v in x]
  return x


def _load_aml_dataset() -> pd.DataFrame:
  path = os.getenv("AML_DATASET_PATH", "").strip()
  if path and os.path.isfile(path):
    df = _read_fraud_csv(path)
  else:
    for p in _AML_CANDIDATES:
      if os.path.isfile(p):
        df = _read_fraud_csv(p)
        break
    else:
      return pd.DataFrame()

  # Chuẩn hóa tên cột
  df = df.rename(columns={
    "local_timestamp": "timestamp",
    "merchant_country": "country",
    "fraud": "is_laundering",
  })
  if "is_laundering" not in df.columns:
    # Nếu không có cột fraud, coi tất cả là không rửa tiền (không phù hợp nhưng tránh lỗi)
    df["is_laundering"] = 0

  df["is_laundering"] = pd.to_numeric(df["is_laundering"], errors="coerce").fillna(0).astype(int)
  df["amount"] = pd.to_numeric(df.get("amount", 0), errors="coerce").fillna(0.0)

  if "night_ratio_30d" not in df.columns:
    df["night_ratio_30d"] = 0.0
  if "device_diversity_30d" not in df.columns:
    df["device_diversity_30d"] = 1.0
  if "distinct_countries_30d" not in df.columns:
    df["distinct_countries_30d"] = 0.0
  if "decline_rate_30d" not in df.columns:
    df["decline_rate_30d"] = 0.0
  if "chargebacks_365d" not in df.columns:
    df["chargebacks_365d"] = 0.0
  if "cross_border" not in df.columns:
    df["cross_border"] = False

  return df.reset_index(drop=True)


def aml_full_analysis() -> Dict[str, Any]:
  """
  Phân tích AML ở mức rule-based:
  - Tính một số KRIs
  - Áp dụng bộ luật đơn giản
  - Đếm số giao dịch bị flag & tỷ lệ is_laundering trong từng luật
  """
  df = _load_aml_dataset()
  if df.empty:
    return {
      "error": "Không tìm thấy dữ liệu AML. Đặt file CSV vào python-api/data/ với tên fraud_transactions.csv hoặc aml_transactions.csv (hoặc set AML_DATASET_PATH).",
    }

  total = len(df)
  laundering_count = int(df["is_laundering"].sum())
  laundering_ratio = float(df["is_laundering"].mean()) if total else 0.0

  # Một số ngưỡng cơ bản từ phân vị của toàn bộ tập
  amount_q90 = float(df["amount"].quantile(0.9))
  amount_q95 = float(df["amount"].quantile(0.95))
  night_high = 0.7
  device_div_q90 = float(df["device_diversity_30d"].quantile(0.9))
  decline_q75 = float(df["decline_rate_30d"].quantile(0.75))

  # Các KRI AML
  kri_defs: List[Dict[str, Any]] = [
    {"name": "night_ratio_30d", "description": "Tỷ lệ giao dịch ban đêm trong 30 ngày", "unit": "%"},
    {"name": "device_diversity_30d", "description": "Số thiết bị khác nhau sử dụng trong 30 ngày", "unit": "số"},
    {"name": "distinct_countries_30d", "description": "Số quốc gia khác nhau trong 30 ngày", "unit": "số"},
    {"name": "decline_rate_30d", "description": "Tỷ lệ bị từ chối trong 30 ngày", "unit": "%"},
    {"name": "chargebacks_365d", "description": "Số chargeback trong 365 ngày", "unit": "số"},
    {"name": "cross_border", "description": "Giao dịch cross-border", "unit": "0/1"},
  ]

  # Thống kê KRI theo nhóm laundering / không laundering
  kri_stats: Dict[str, Any] = {}
  for k in ["night_ratio_30d", "device_diversity_30d", "distinct_countries_30d", "decline_rate_30d", "chargebacks_365d"]:
    if k not in df.columns:
      continue
    s = df.groupby("is_laundering")[k].agg(["mean", "median", "std", "min", "max"]).round(4)
    kri_stats[k] = {
      "laundering": s.loc[1].to_dict() if 1 in s.index else {},
      "clean": s.loc[0].to_dict() if 0 in s.index else {},
    }

  # Bộ luật rule-based AML
  rules: Dict[str, pd.Series] = {}

  # Luật 1: cross-border với số tiền rất lớn
  rules["RULE_HIGH_AMOUNT_CROSS_BORDER"] = (
    (df["cross_border"].astype(str).str.upper().isin(["TRUE", "1", "YES"])) &
    (df["amount"] >= amount_q95)
  )

  # Luật 2: hoạt động ban đêm cao + nhiều thiết bị (nghi ngờ structuring/smurfing)
  rules["RULE_NIGHT_ACTIVITY_MULTI_DEVICE"] = (
    (df["night_ratio_30d"] >= night_high) &
    (df["device_diversity_30d"] >= device_div_q90)
  )

  # Luật 3: nhiều quốc gia + cross-border
  rules["RULE_MULTI_COUNTRY_CROSS_BORDER"] = (
    (df["distinct_countries_30d"] >= 2) &
    (df["cross_border"].astype(str).str.upper().isin(["TRUE", "1", "YES"]))
  )

  # Luật 4: lịch sử chargeback + tỷ lệ bị từ chối cao
  rules["RULE_CHARGEBACK_AND_DECLINES"] = (
    (df["chargebacks_365d"] > 0) &
    (df["decline_rate_30d"] >= decline_q75)
  )

  # Luật 5: tần suất & số tiền cao bất thường (structuring quanh ngưỡng q90)
  if "txn_counts" in df.columns:
    txn_numeric = pd.to_numeric(df["txn_counts"], errors="coerce")
    if txn_numeric.notna().any():
      txn_q75 = float(txn_numeric.quantile(0.75))
      rules["RULE_STRUCTURING_AROUND_THRESHOLD"] = (
        (df["amount"] >= 0.8 * amount_q90) &
        (df["amount"] <= 1.2 * amount_q90) &
        (txn_numeric >= txn_q75)
      )

  # Tính thống kê cho từng luật
  rule_stats: List[Dict[str, Any]] = []
  suspicion_score = np.zeros(len(df), dtype=float)

  for name, mask in rules.items():
    flagged = df[mask]
    count_flagged = int(mask.sum())
    laundering_flagged = int(flagged["is_laundering"].sum())
    ratio_flagged = float(flagged["is_laundering"].mean()) if len(flagged) else 0.0
    rule_stats.append({
      "rule": name,
      "description": {
        "RULE_HIGH_AMOUNT_CROSS_BORDER": "Cross-border với số tiền thuộc nhóm cao nhất (q95).",
        "RULE_NIGHT_ACTIVITY_MULTI_DEVICE": "Tỷ lệ giao dịch ban đêm cao và dùng nhiều thiết bị.",
        "RULE_MULTI_COUNTRY_CROSS_BORDER": "Giao dịch qua từ ≥2 quốc gia và có yếu tố cross-border.",
        "RULE_CHARGEBACK_AND_DECLINES": "Có chargeback đồng thời tỷ lệ bị từ chối cao.",
        "RULE_STRUCTURING_AROUND_THRESHOLD": "Nhiều giao dịch quanh ngưỡng số tiền lớn với tần suất cao.",
      }.get(name, ""),
      "flagged_count": count_flagged,
      "laundering_count": laundering_flagged,
      "laundering_ratio_flagged": ratio_flagged,
      "laundering_ratio_overall": laundering_ratio,
    })
    suspicion_score += mask.astype(float)

  # Tính độ nghi ngờ tổng hợp (0–1) dựa trên số luật vi phạm
  max_rules = suspicion_score.max() or 1.0
  normalized_score = suspicion_score / max_rules

  out: Dict[str, Any] = {
    "source": "rule-based",
    "transactions_count": total,
    "laundering_count": laundering_count,
    "laundering_ratio_pct": round(laundering_ratio * 100, 4),
    "kri_list": kri_defs,
    "kri_stats": kri_stats,
    "rules": rule_stats,
    "suspicion_score_summary": {
      "max_rules_triggered": int(max_rules),
      "mean_score": float(normalized_score.mean()),
      "p95_score": float(np.percentile(normalized_score, 95)),
    },
  }
  return _json_safe(out)

