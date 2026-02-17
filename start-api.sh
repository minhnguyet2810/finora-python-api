#!/bin/bash
# Chạy Python API (port 8000). Chạy từ thư mục nguyet-fin-engine HOẶC từ python-api đều được.
cd "$(dirname "$0")"

PID=$(lsof -nP -iTCP:8000 -sTCP:LISTEN 2>/dev/null | awk 'NR>1 {print $2}' | head -1)
if [ -n "$PID" ]; then
  echo "Đang dừng tiến trình $PID trên port 8000..."
  kill -9 "$PID" 2>/dev/null
  sleep 2
fi

echo "Khởi động Python API tại http://127.0.0.1:8000"
exec python3 -m uvicorn main:app --reload --port 8000
