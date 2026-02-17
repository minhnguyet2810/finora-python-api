import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

# Tránh cảnh báo "not a writable directory" của Matplotlib (statsmodels/arch dùng matplotlib)
_mplconfig = Path(__file__).resolve().parent / ".mplconfig"
_mplconfig.mkdir(parents=True, exist_ok=True)
if "MPLCONFIGDIR" not in os.environ:
  os.environ["MPLCONFIGDIR"] = str(_mplconfig)

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from news_stream import macro_news_worker
from compliance_engine import get_compliance_alerts_for_ticker
from compliance_engine import compliance_war_room_analysis
from credit_scoring import credit_expected_loss_analysis, credit_risk_full_analysis
from fraud_detection import fraud_full_analysis, fraud_predict_single
from aml_detection import aml_full_analysis
from var_analysis import topic4_var_analysis
from quant_engine import (
  backtest_arima_strategy,
  econometric_forecasting_insights,
  monte_carlo_risk,
  predict_with_arima_garch_sentiment,
  realtime_alpha_signal,
  stress_test_portfolio,
  zone1_market_risk_analysis,
)


class PredictRequest(BaseModel):
  ticker: str
  horizon: int = 7
  model: str = "arima-garch"


class FraudPredictRequest(BaseModel):
  amount: float
  payment_type: str = "card"
  country: str = "VN"
  device_id: str = "unknown"
  ip_address: str = "unknown"
  night_ratio_30d: Optional[float] = None
  device_diversity_30d: Optional[float] = None
  ip_risk: Optional[float] = None
  amount_velocity: Optional[float] = None


news_task: Optional[asyncio.Task] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
  global news_task
  news_task = asyncio.create_task(macro_news_worker(interval_seconds=60))
  yield
  if news_task:
    news_task.cancel()
    try:
      await news_task
    except asyncio.CancelledError:
      pass


app = FastAPI(title="Finora Quant Engine", lifespan=lifespan)

frontend_origin = os.getenv("FRONTEND_ORIGIN", "").strip()
allow_origins = [
  "http://localhost:3000",
  "http://127.0.0.1:3000",
]
if frontend_origin:
  allow_origins.append(frontend_origin)

app.add_middleware(
  CORSMiddleware,
  allow_origins=allow_origins,
  allow_credentials=True,
  allow_methods=["*"],
  allow_headers=["*"],
)


@app.get("/health")
def health():
  return {"ok": True}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
  """Chấp nhận WebSocket để tránh 403 khi IDE/browser thử kết nối."""
  await websocket.accept()
  try:
    while True:
      _ = await websocket.receive_text()
  except WebSocketDisconnect:
    pass


@app.post("/predict")
def predict(payload: PredictRequest):
  horizon = min(max(payload.horizon, 1), 30)
  model = payload.model if payload.model in ("arima", "arima-garch") else "arima-garch"
  return predict_with_arima_garch_sentiment(payload.ticker, horizon=horizon, model=model)


@app.get("/risk/monte-carlo/{ticker}")
def risk_monte_carlo(
  ticker: str,
  days: int = Query(default=30, ge=1, le=365),
  simulations: int = Query(default=5000, ge=100, le=50000),
):
  return monte_carlo_risk(ticker, days=days, simulations=simulations)


@app.get("/risk/monte-carlo")
def risk_monte_carlo_query(
  ticker: str = Query(...),
  days: int = Query(default=30, ge=1, le=365),
  simulations: int = Query(default=5000, ge=100, le=50000),
):
  return monte_carlo_risk(ticker, days=days, simulations=simulations)


@app.get("/risk/zone1/{ticker}")
def risk_zone1_market(
  ticker: str,
  days: int = Query(default=30, ge=1, le=365),
  simulations: int = Query(default=10000, ge=100, le=50000),
):
  return zone1_market_risk_analysis(ticker, days=days, simulations=simulations)


@app.get("/backtest/{ticker}")
def backtest(
  ticker: str,
  start_date: str = Query(...),
  end_date: str = Query(...),
  hold_days: int = Query(default=7, ge=1, le=60),
  model: str = Query(default="arima-garch"),
):
  model_mode = model if model in ("arima", "arima-garch") else "arima-garch"
  return backtest_arima_strategy(ticker, start_date=start_date, end_date=end_date, hold_days=hold_days, model=model_mode)


@app.get("/alpha/{ticker}")
def alpha(ticker: str, model: str = Query(default="arima-garch")):
  model_mode = model if model in ("arima", "arima-garch") else "arima-garch"
  return realtime_alpha_signal(ticker, model=model_mode)


@app.get("/fundamentals/{ticker}")
def fundamentals(ticker: str):
  """PE, PB placeholder — frontend gọi để tránh 404; có thể bổ sung dữ liệu thực sau."""
  return {"pe_ratio": None, "pb_ratio": None, "ticker": ticker.upper()}


@app.get("/econometrics/insights/{ticker}")
def econometrics_insights(ticker: str):
  return econometric_forecasting_insights(ticker)


@app.get("/risk/stress-test")
def risk_stress_test(
  tickers: str = Query(default="HPG,CEO,VCI"),
):
  symbols = [x.strip().upper() for x in tickers.split(",") if x.strip()]
  return stress_test_portfolio(symbols)


@app.get("/credit/expected-loss/{ticker}")
def credit_expected_loss(ticker: str):
  return credit_expected_loss_analysis(ticker)


@app.get("/credit/full-analysis/{ticker}")
def credit_full_analysis(ticker: str):
  return credit_risk_full_analysis(ticker)


@app.get("/compliance/war-room/{ticker}")
def compliance_war_room(ticker: str):
  return compliance_war_room_analysis(ticker)


@app.get("/compliance/alerts/{ticker}")
def compliance_alerts(ticker: str, limit: int = Query(default=50, ge=1, le=200)):
  return get_compliance_alerts_for_ticker(ticker, limit=limit)


# ----- Chủ đề 2: Phát hiện giao dịch gian lận (Fintech) -----


@app.get("/fraud/analysis")
def fraud_analysis():
  """Phân tích đầy đủ: KRIs, mô hình ML, ngưỡng cảnh báo, quy trình phản ứng."""
  return fraud_full_analysis()


@app.post("/fraud/predict")
def fraud_predict(payload: FraudPredictRequest):
  """Dự đoán rủi ro gian lận cho một giao dịch (dùng ML nếu đã gọi GET /fraud/analysis trước đó)."""
  return fraud_predict_single(
    amount=payload.amount,
    payment_type=payload.payment_type,
    country=payload.country,
    device_id=payload.device_id,
    ip_address=payload.ip_address,
    night_ratio_30d=payload.night_ratio_30d,
    device_diversity_30d=payload.device_diversity_30d,
    ip_risk=payload.ip_risk,
    amount_velocity=payload.amount_velocity,
  )


# ----- Chủ đề 3: AML — Rủi ro tuân thủ & rửa tiền -----


@app.get("/aml/analysis")
def aml_analysis():
  """Phân tích rule-based AML: KRIs, luật, số giao dịch nghi ngờ."""
  return aml_full_analysis()


@app.get("/var/topic4")
def var_topic4():
  """VaR/CVaR cho dataset Topic_4_VaR*.csv (single asset + portfolio)."""
  return topic4_var_analysis()
