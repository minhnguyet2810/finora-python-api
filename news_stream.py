import asyncio
import hashlib
import re
from datetime import datetime, timezone
from typing import List

try:
  import feedparser
except Exception:
  feedparser = None

from db import get_supabase_client


MACRO_SOURCES = [
  "https://cafef.vn/RSS/thi-truong-chung-khoan.rss",
  "https://vietstock.vn/RSS/chung-khoan.rss",
  "https://vietstock.vn/RSS/kinh-te.rss",
]

MACRO_ALERT_KEYWORDS = [
  "lãi suất",
  "lai suat",
  "tăng lãi suất",
  "tang lai suat",
  "interest rate",
  "inflation",
  "lạm phát",
  "lam phat",
  "gdp",
]
TRACKED_TICKERS = {"VCI", "HPG", "CEO", "VIC"}


def _normalize(text: str) -> str:
  return " ".join((text or "").strip().split())


def _fetch_feed_entries(url: str) -> List[dict]:
  if feedparser is None:
    return []
  parsed = feedparser.parse(url)
  out = []
  for item in parsed.entries[:30]:
    out.append(
      {
        "title": _normalize(getattr(item, "title", "")),
        "summary": _normalize(getattr(item, "summary", "")),
        "link": _normalize(getattr(item, "link", "")),
        "published_at": _normalize(getattr(item, "published", "")),
        "source": url,
      }
    )
  return out


def _contains_macro_signal(text: str) -> bool:
  lower = text.lower()
  return any(k in lower for k in MACRO_ALERT_KEYWORDS)


def _macro_severity_from_text(text: str) -> str:
  lower = text.lower()
  if any(k in lower for k in ["luật chứng khoán", "chinh sach", "decree", "thông tư", "thong tu"]):
    return "critical"
  if any(k in lower for k in ["tăng lãi suất", "tang lai suat", "lạm phát", "lam phat", "interest rate", "inflation"]):
    return "high"
  if any(k in lower for k in ["thuế", "tax", "fee", "phí", "phi"]):
    return "medium"
  return "low"


def _content_hash(title: str, link: str) -> str:
  raw = f"{title}|{link}".encode("utf-8")
  return hashlib.sha256(raw).hexdigest()[:20]


def _extract_ticker(text: str) -> str:
  matches = re.findall(r"\b[A-Z]{3}\b", (text or "").upper())
  for candidate in matches:
    if candidate in TRACKED_TICKERS:
      return candidate
  return "MACRO"


def _generate_chairman_view(title: str, summary: str) -> str:
  api_key = __import__("os").getenv("GOOGLE_API_KEY") or __import__("os").getenv("GEMINI_API_KEY")
  if api_key:
    try:
      import google.generativeai as genai

      genai.configure(api_key=api_key)
      model = genai.GenerativeModel("gemini-1.5-flash")
      prompt = (
        "Viết một bản tin ngắn kiểu 'Góc nhìn Chairman' (3-4 câu, tiếng Việt), "
        "đưa góc nhìn hành động cho nhà đầu tư trước tin vĩ mô sau.\n"
        f"Tiêu đề: {title}\nTóm tắt: {summary}\n"
      )
      result = model.generate_content(prompt)
      text = (result.text or "").strip()
      if text:
        return text
    except Exception:
      pass
  return (
    "Góc nhìn Chairman: Tin vĩ mô này có thể làm tăng độ biến động ngắn hạn của thị trường. "
    "Ưu tiên quản trị rủi ro theo từng vùng, giảm đòn bẩy và quan sát phản ứng của dòng tiền "
    "trước khi mở rộng vị thế."
  )


def _upsert_news_and_alerts(entries: List[dict]) -> None:
  supabase = get_supabase_client()
  if not supabase:
    return

  for entry in entries:
    title = entry["title"]
    summary = entry["summary"]
    link = entry["link"]
    ticker = _extract_ticker(f"{title} {summary}")
    key = _content_hash(title, link)
    content = f"{summary}\nNguồn: {entry['source']}\nLink: {link}".strip()

    try:
      supabase.table("blog_posts").upsert(
        {
          "slug": f"news-{key}",
          "title": title or f"Tin vĩ mô {key}",
          "content": content,
          "type": "news_feed",
          "ticker": ticker,
          "created_at": datetime.now(timezone.utc).isoformat(),
        },
        on_conflict="slug",
      ).execute()
    except Exception:
      # Keep stream running even if one insert fails.
      pass

    signal_text = f"{title}\n{summary}"
    if _contains_macro_signal(signal_text):
      severity = _macro_severity_from_text(signal_text)
      try:
        chairman = _generate_chairman_view(title, summary)
        supabase.table("blog_posts").upsert(
          {
            "slug": f"chairman-{key}",
            "title": f"Góc nhìn Chairman: {title[:90]}",
            "content": chairman,
            "type": "chairman_view",
            "ticker": ticker,
            "created_at": datetime.now(timezone.utc).isoformat(),
          },
          on_conflict="slug",
        ).execute()
      except Exception:
        pass
      try:
        supabase.table("compliance_alerts").upsert(
          {
            "external_id": f"macro-{key}",
            "title": "Macro trigger: Interest/GDP",
            "description": f"Phát hiện tin vĩ mô nhạy cảm: {title}",
            "severity": severity,
            "status": "open",
            "ticker": ticker,
            "created_at": datetime.now(timezone.utc).isoformat(),
          },
          on_conflict="external_id",
        ).execute()
      except Exception:
        pass


async def macro_news_worker(interval_seconds: int = 60) -> None:
  while True:
    try:
      gathered: List[dict] = []
      for source in MACRO_SOURCES:
        try:
          entries = await asyncio.to_thread(_fetch_feed_entries, source)
          gathered.extend(entries)
        except Exception:
          continue
      if gathered:
        await asyncio.to_thread(_upsert_news_and_alerts, gathered)
    except Exception:
      pass
    await asyncio.sleep(interval_seconds)
