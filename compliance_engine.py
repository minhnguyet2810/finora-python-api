from typing import Dict, List

from db import get_supabase_client


def _severity_to_score(severity: str) -> int:
  mapping = {
    "low": 25,
    "medium": 50,
    "high": 80,
    "critical": 95,
  }
  return mapping.get((severity or "medium").lower(), 50)


def get_compliance_alerts_for_ticker(ticker: str, limit: int = 50) -> Dict[str, object]:
  ticker = ticker.upper()
  supabase = get_supabase_client()
  if not supabase:
    return {"ticker": ticker, "alerts": [], "summary": {"total": 0, "open": 0, "avg_severity": 0.0}}

  try:
    response = (
      supabase
      .table("compliance_alerts")
      .select("id,title,description,severity,status,created_at,ticker")
      .eq("ticker", ticker)
      .order("created_at", desc=True)
      .limit(limit)
      .execute()
    )
    rows: List[dict] = response.data or []
  except Exception:
    rows = []

  open_alerts = 0
  severity_scores: List[int] = []
  for row in rows:
    status = str(row.get("status") or "").lower()
    if status in ("", "open", "new", "pending"):
      open_alerts += 1
    severity_scores.append(_severity_to_score(str(row.get("severity") or "medium")))

  avg_severity = (sum(severity_scores) / len(severity_scores)) if severity_scores else 0.0
  return {
    "ticker": ticker,
    "alerts": rows,
    "summary": {
      "total": len(rows),
      "open": open_alerts,
      "avg_severity": round(float(avg_severity), 2),
      "max_severity": max(severity_scores) if severity_scores else 0,
    },
  }


def _likelihood_bucket(score: float) -> int:
  if score < 20:
    return 1
  if score < 40:
    return 2
  if score < 60:
    return 3
  if score < 80:
    return 4
  return 5


def _impact_bucket(severity_score: int) -> int:
  if severity_score <= 25:
    return 1
  if severity_score <= 45:
    return 2
  if severity_score <= 65:
    return 3
  if severity_score <= 85:
    return 4
  return 5


def compliance_war_room_analysis(ticker: str) -> Dict[str, object]:
  symbol = ticker.upper()
  supabase = get_supabase_client()
  if not supabase:
    return {
      "ticker": symbol,
      "error": "No Supabase connection",
      "aml": {"volume_spike": False, "spike_ratio": 0.0, "recent_volume": 0.0, "avg20_volume": 0.0},
      "macro_compliance": {"severity": "low", "matched_keywords": []},
      "risk_matrix_5x5": [[0] * 5 for _ in range(5)],
    }

  rows: List[dict] = []
  try:
    response = (
      supabase
      .table("compliance_alerts")
      .select("id,title,description,severity,status,created_at,ticker")
      .eq("ticker", symbol)
      .order("created_at", desc=True)
      .limit(100)
      .execute()
    )
    rows = response.data or []
  except Exception:
    rows = []

  recent_volume = 0.0
  avg20_volume = 0.0
  spike_ratio = 0.0
  volume_spike = False
  try:
    price_response = (
      supabase
      .table("stock_prices")
      .select("volume,timestamp")
      .eq("ticker", symbol)
      .order("timestamp", desc=True)
      .limit(40)
      .execute()
    )
    price_rows = price_response.data or []
    vols = [float(r.get("volume") or 0.0) for r in price_rows if float(r.get("volume") or 0.0) > 0]
    if vols:
      recent_volume = vols[0]
      base = vols[1:21] if len(vols) > 5 else vols[1:]
      avg20_volume = float(sum(base) / len(base)) if base else 0.0
      if avg20_volume > 0:
        spike_ratio = recent_volume / avg20_volume
        volume_spike = spike_ratio >= 3.0
  except Exception:
    pass

  macro_keywords = ["lạm phát", "lam phat", "tăng lãi suất", "tang lai suat", "thuế", "tax", "luật chứng khoán", "chinh sach"]
  matched_keywords: List[str] = []
  for row in rows[:30]:
    content = f"{row.get('title') or ''} {row.get('description') or ''}".lower()
    for key in macro_keywords:
      if key in content and key not in matched_keywords:
        matched_keywords.append(key)
  macro_severity = "low"
  if any(k in matched_keywords for k in ["luật chứng khoán", "chinh sach"]):
    macro_severity = "critical"
  elif any(k in matched_keywords for k in ["tăng lãi suất", "tang lai suat", "lạm phát", "lam phat"]):
    macro_severity = "high"
  elif matched_keywords:
    macro_severity = "medium"

  matrix = [[0 for _ in range(5)] for _ in range(5)]
  for row in rows:
    severity_score = _severity_to_score(str(row.get("severity") or "medium"))
    likelihood_base = 70 if str(row.get("status") or "").lower() in ("open", "new", "pending", "") else 35
    if volume_spike:
      likelihood_base += 15
    l_idx = _likelihood_bucket(float(likelihood_base)) - 1
    i_idx = _impact_bucket(severity_score) - 1
    matrix[l_idx][i_idx] += 1

  if volume_spike:
    # Inject AML abnormal volume as a dedicated high-impact risk cell.
    matrix[4][3] += 1

  return {
    "ticker": symbol,
    "aml": {
      "volume_spike": volume_spike,
      "spike_ratio": round(float(spike_ratio), 4),
      "recent_volume": round(float(recent_volume), 4),
      "avg20_volume": round(float(avg20_volume), 4),
      "rule": "recent_volume >= 300% * avg_20_sessions",
    },
    "macro_compliance": {
      "severity": macro_severity,
      "matched_keywords": matched_keywords,
    },
    "risk_matrix_5x5": matrix,
    "alerts_count": len(rows),
  }
