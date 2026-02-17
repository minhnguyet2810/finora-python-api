"""
Chủ đề 2: Phát hiện giao dịch gian lận trong hệ thống thanh toán Fintech.
- KRIs: night_ratio_30d, device_diversity_30d, ip_risk, spending_trend, amount_velocity
- Mô hình ML đơn giản (Logistic Regression) + rule-based gợi ý ngưỡng cảnh báo.
"""
import math
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.join(_BASE_DIR, "data")
# Ưu tiên số liệu của bạn: đặt file vào data/ với một trong các tên sau (hoặc set FRAUD_DATASET_PATH)
_FRAUD_CANDIDATES = [
  os.path.join(_DATA_DIR, "fraud_transactions.csv"),
  os.path.join(_DATA_DIR, "transactions.csv"),
  os.path.join(_DATA_DIR, "giao_dich.csv"),
  os.path.join(_DATA_DIR, "so_lieu_giao_dich.csv"),
  os.path.join(_BASE_DIR, "fraud_transactions.csv"),
]
_MAX_ROWS = 80_000  # Giới hạn mẫu để API ~10–20s

# Cache mô hình sau lần train đầu tiên để dùng cho predict
_cached_model: Optional[LogisticRegression] = None
_cached_scaler: Optional[StandardScaler] = None
_cached_feature_cols: List[str] = []


def _json_safe(x: Any) -> Any:
  if isinstance(x, (int, float)):
    return x if math.isfinite(x) else None
  if isinstance(x, dict):
    return {k: _json_safe(v) for k, v in x.items()}
  if isinstance(x, (list, tuple)):
    return [_json_safe(v) for v in x]
  return x


def _find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
  cols = {str(c).strip().lower(): c for c in df.columns}
  for key in candidates:
    k = key.strip().lower()
    if k in cols:
      return cols[k]
  return None


def _read_fraud_csv(path: str) -> pd.DataFrame:
  """Đọc CSV, tự nhận diện dấu ; và dấu phẩy thập phân (dataset Topic_2)."""
  try:
    with open(path, "r", encoding="utf-8") as f:
      first = f.readline()
  except Exception:
    return pd.read_csv(path, nrows=_MAX_ROWS)

  # Nếu file dùng ; làm separator (như Topic_2_fraud_dataset) thì dùng sep=';' và decimal=','
  if ";" in first and first.count(";") >= first.count(","):
    return pd.read_csv(path, sep=";", decimal=",", nrows=_MAX_ROWS)

  # Mặc định: CSV chuẩn với dấu phẩy
  return pd.read_csv(path, nrows=_MAX_ROWS)


def _load_fraud_dataset() -> pd.DataFrame:
  # 1) Số liệu của bạn: set env FRAUD_DATASET_PATH trỏ tới file CSV
  path = os.getenv("FRAUD_DATASET_PATH", "").strip()
  if path and os.path.isfile(path):
    df = _read_fraud_csv(path)
  else:
    # 2) Tìm file trong data/ hoặc thư mục python-api (ưu tiên file bạn đặt vào)
    for p in _FRAUD_CANDIDATES:
      if os.path.isfile(p):
        df = _read_fraud_csv(p)
        break
    else:
      return pd.DataFrame()

  # Chuẩn hóa tên cột
  ts_col = _find_col(df, ["timestamp", "datetime", "date", "time", "created_at"])
  amt_col = _find_col(df, ["amount", "amt", "transaction_amount", "value"])
  pay_col = _find_col(df, ["payment_type", "type", "channel", "payment_method"])
  country_col = _find_col(df, ["country", "country_code", "merchant_country"])
  device_col = _find_col(df, ["device", "device_id", "device_type", "device_id"])
  ip_col = _find_col(df, ["ip_address", "ip", "client_ip"])
  fraud_col = _find_col(df, ["is_fraud", "fraud", "label", "target", "class"])
  user_col = _find_col(df, ["user_id", "user", "customer_id", "account_id"])

  if fraud_col is None or amt_col is None:
    return pd.DataFrame()

  df = df.rename(columns={
    **( {ts_col: "timestamp"} if ts_col else {}),
    **( {amt_col: "amount"} if amt_col else {}),
    **( {pay_col: "payment_type"} if pay_col else {}),
    **( {country_col: "country"} if country_col else {}),
    **( {device_col: "device_id"} if device_col else {}),
    **( {ip_col: "ip_address"} if ip_col else {}),
    **( {fraud_col: "is_fraud"} if fraud_col else {}),
    **( {user_col: "user_id"} if user_col else {}),
  })

  df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0)
  df["is_fraud"] = pd.to_numeric(df["is_fraud"], errors="coerce").fillna(0).astype(int)
  df["is_fraud"] = (df["is_fraud"] > 0).astype(int)

  if "timestamp" in df.columns:
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
  if "user_id" not in df.columns:
    df["user_id"] = "user_" + df.index.astype(str)
  if "device_id" not in df.columns:
    df["device_id"] = "device_" + (df.index % 10).astype(str)
  if "ip_address" not in df.columns:
    df["ip_address"] = "ip_" + (df.index % 100).astype(str)
  if "payment_type" not in df.columns:
    df["payment_type"] = "card"
  if "country" not in df.columns:
    df["country"] = "VN"

  df = df.dropna(subset=["amount", "is_fraud"])
  if len(df) < 200 or df["is_fraud"].nunique() < 2:
    return pd.DataFrame()
  return df.reset_index(drop=True)


def _compute_kris(df: pd.DataFrame) -> pd.DataFrame:
  """Tính các KRI theo user (rolling 30d nếu có timestamp)."""
  df = df.copy()
  if "timestamp" not in df.columns or df["timestamp"].isna().all():
    df["_hour"] = 12
    df["_date"] = 0
  else:
    df["_hour"] = df["timestamp"].dt.hour
    df["_date"] = (df["timestamp"].astype("int64") // 10**9 // 86400).astype(int)

  # night_ratio_30d: tỷ lệ giao dịch ban đêm (22h–6h)
  night = ((df["_hour"] >= 22) | (df["_hour"] < 6)).astype(int)
  df["_night"] = night
  grp = df.groupby("user_id", as_index=False).agg(
    night_ratio_30d=("_night", "mean"),
    device_diversity_30d=("device_id", "nunique"),
    tx_count_30d=("user_id", "count"),
    amount_sum_30d=("amount", "sum"),
    amount_mean_30d=("amount", "mean"),
  )
  grp["night_ratio_30d"] = (grp["night_ratio_30d"] * 100).round(2)
  # ip_risk: tỷ lệ fraud theo IP (ước lượng rủi ro địa chỉ IP)
  ip_fraud = df.groupby("ip_address", as_index=False).agg(
    ip_fraud_rate=("is_fraud", "mean"),
    ip_count=("is_fraud", "count"),
  )
  ip_fraud["ip_risk"] = (ip_fraud["ip_fraud_rate"] * 100).round(1)
  df = df.merge(ip_fraud[["ip_address", "ip_risk"]], on="ip_address", how="left")
  # spending_trend: so với mean của user (z-score đơn giản)
  df = df.merge(
    grp[["user_id", "amount_mean_30d", "amount_sum_30d", "night_ratio_30d", "device_diversity_30d", "tx_count_30d"]],
    on="user_id",
    how="left",
  )
  df["spending_trend"] = (
    (df["amount"] - df["amount_mean_30d"].replace(0, np.nan))
    .fillna(0)
    .clip(-1e9, 1e9)
  )
  df["amount_velocity"] = df["tx_count_30d"].fillna(0)
  return df


def fraud_full_analysis() -> Dict[str, Any]:
  """
  Phân tích đầy đủ: load dữ liệu, tính KRIs, huấn luyện mô hình, trả về thống kê KRIs + metrics + ngưỡng gợi ý.
  """
  df = _load_fraud_dataset()
  if df.empty:
    return {
      "error": "Chưa có số liệu giao dịch. Bạn đặt file CSV của mình vào python-api/data/ với tên fraud_transactions.csv hoặc transactions.csv (hoặc set biến môi trường FRAUD_DATASET_PATH). Cột cần có: timestamp, amount, is_fraud (hoặc fraud/label); tùy chọn: user_id, payment_type, country, device_id, ip_address.",
      "kris": {},
      "model_metrics": {},
      "alert_thresholds": {},
    }

  df = _compute_kris(df)

  # Chuẩn bị features cho ML
  feature_cols = ["night_ratio_30d", "device_diversity_30d", "ip_risk", "spending_trend", "amount_velocity", "amount"]
  for c in feature_cols:
    if c not in df.columns:
      df[c] = 0
  df[feature_cols] = df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)

  # Encode categorical nếu có
  if "payment_type" in df.columns and df["payment_type"].dtype == object:
    le = LabelEncoder()
    df["_pay_enc"] = le.fit_transform(df["payment_type"].astype(str))
    feature_cols = feature_cols + ["_pay_enc"]
  X = df[feature_cols].astype(float)
  y = df["is_fraud"]

  scaler = StandardScaler()
  X_scaled = scaler.fit_transform(X)
  X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42, stratify=y)

  model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
  model.fit(X_train, y_train)
  y_pred = model.predict(X_test)
  y_proba = model.predict_proba(X_test)[:, 1]

  # Cache để dùng cho fraud_predict_single
  global _cached_model, _cached_scaler, _cached_feature_cols
  _cached_model = model
  _cached_scaler = scaler
  _cached_feature_cols = list(feature_cols)

  auc = float(roc_auc_score(y_test, y_proba))
  precision = float(precision_score(y_test, y_pred, zero_division=0))
  recall = float(recall_score(y_test, y_pred, zero_division=0))
  f1 = float(f1_score(y_test, y_pred, zero_division=0))
  accuracy = float(accuracy_score(y_test, y_pred))
  tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

  # Thống kê KRI theo nhãn
  kri_stats: Dict[str, Any] = {}
  for kri in ["night_ratio_30d", "device_diversity_30d", "ip_risk", "amount_velocity"]:
    if kri not in df.columns:
      continue
    s = df.groupby("is_fraud")[kri].agg(["mean", "median", "std", "min", "max"]).round(4)
    kri_stats[kri] = {"fraud": s.loc[1].to_dict() if 1 in s.index else {}, "legit": s.loc[0].to_dict() if 0 in s.index else {}}

  # Ngưỡng cảnh báo gợi ý (dựa trên phân vị 75–90 của KRI ở nhóm fraud)
  alert_thresholds: Dict[str, float] = {}
  for kri in ["night_ratio_30d", "device_diversity_30d", "ip_risk"]:
    if kri not in df.columns:
      continue
    fraud_vals = df.loc[df["is_fraud"] == 1, kri].dropna()
    if len(fraud_vals) > 10:
      alert_thresholds[kri] = float(np.percentile(fraud_vals, 75))
  alert_thresholds["model_risk_score_min"] = 0.5  # ngưỡng xác suất ML

  # Feature importance (hệ số chuẩn hóa)
  coef = model.coef_[0]
  importance = {feature_cols[i]: round(float(coef[i]), 6) for i in range(len(feature_cols))}

  out = {
    "source": "live",
    "transactions_count": int(len(df)),
    "fraud_count": int(df["is_fraud"].sum()),
    "fraud_ratio_pct": round(float(df["is_fraud"].mean() * 100), 4),
    "kris": kri_stats,
    "kri_list": [
      {"name": "night_ratio_30d", "description": "Tỷ lệ giao dịch ban đêm (22h–6h) trong 30 ngày", "unit": "%"},
      {"name": "device_diversity_30d", "description": "Số thiết bị khác nhau dùng trong 30 ngày", "unit": "số"},
      {"name": "ip_risk", "description": "Độ rủi ro địa chỉ IP (tỷ lệ fraud theo IP)", "unit": "%"},
      {"name": "spending_trend", "description": "Xu hướng chi tiêu so với trung bình user", "unit": "chênh lệch"},
      {"name": "amount_velocity", "description": "Số giao dịch trong 30 ngày", "unit": "số"},
    ],
    "model_metrics": {
      "roc_auc": round(auc, 4),
      "precision": round(precision, 4),
      "recall": round(recall, 4),
      "f1": round(f1, 4),
      "accuracy": round(accuracy, 4),
      "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
      "feature_importance": importance,
    },
    "alert_thresholds": _json_safe(alert_thresholds),
    "response_workflow": [
      "Cảnh báo: kiểm tra bổ sung (2FA, OTP)",
      "Tạm giữ giao dịch nếu risk_score > 0.8",
      "Yêu cầu xác minh người dùng khi nhiều KRI vượt ngưỡng",
    ],
  }
  return _json_safe(out)


def fraud_predict_single(
  amount: float,
  payment_type: str = "card",
  country: str = "VN",
  device_id: str = "unknown",
  ip_address: str = "unknown",
  night_ratio_30d: Optional[float] = None,
  device_diversity_30d: Optional[float] = None,
  ip_risk: Optional[float] = None,
  amount_velocity: Optional[float] = None,
) -> Dict[str, Any]:
  """
  Dự đoán rủi ro gian lận cho một giao dịch. Dùng mô hình đã train (sau khi gọi fraud_full_analysis);
  nếu chưa có data thì trả về ước lượng rule-based.
  """
  global _cached_model, _cached_scaler, _cached_feature_cols
  if _cached_model is not None and _cached_scaler is not None and _cached_feature_cols:
    # Dùng mô hình đã cache
    spending_trend = 0.0
    row = {
      "night_ratio_30d": night_ratio_30d if night_ratio_30d is not None else 0.0,
      "device_diversity_30d": device_diversity_30d if device_diversity_30d is not None else 1.0,
      "ip_risk": ip_risk if ip_risk is not None else 0.0,
      "spending_trend": spending_trend,
      "amount_velocity": amount_velocity if amount_velocity is not None else 1.0,
      "amount": float(amount),
    }
    if "_pay_enc" in _cached_feature_cols:
      row["_pay_enc"] = 0
    X = np.array([[row.get(c, 0) for c in _cached_feature_cols]], dtype=float)
    X_scaled = _cached_scaler.transform(X)
    proba = _cached_model.predict_proba(X_scaled)[0, 1]
    risk_score = float(proba)
    return _json_safe({
      "risk_score": round(risk_score, 4),
      "label": "high_risk" if risk_score >= 0.5 else "low_risk",
      "message": "Kết quả từ mô hình ML (đã train từ dữ liệu giao dịch).",
    })

  # Rule-based fallback khi chưa có dataset hoặc chưa gọi full_analysis
  analysis = fraud_full_analysis()
  if analysis.get("error"):
    night_risk = 0.0
    device_risk = 0.2 if device_id == "unknown" else 0.0
    ip_risk_val = 0.3 if ip_address == "unknown" else 0.1
    amount_risk = min(1.0, amount / 50_000_000) if amount > 0 else 0
    risk_score = (night_risk * 0.2 + device_risk * 0.2 + ip_risk_val * 0.3 + amount_risk * 0.3)
    return _json_safe({
      "risk_score": round(risk_score, 4),
      "label": "high_risk" if risk_score >= 0.5 else "low_risk",
      "message": "Ước lượng rule-based (chưa có dữ liệu để train mô hình). Đặt fraud_transactions.csv vào python-api/data/ và gọi GET /fraud/analysis để dùng ML.",
    })

  # Vừa train xong, đã set cache — gọi lại predict
  return fraud_predict_single(
    amount=amount,
    payment_type=payment_type,
    country=country,
    device_id=device_id,
    ip_address=ip_address,
    night_ratio_30d=night_ratio_30d,
    device_diversity_30d=device_diversity_30d,
    ip_risk=ip_risk,
    amount_velocity=amount_velocity,
  )
