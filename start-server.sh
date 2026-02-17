#!/bin/bash
# Giải phóng port 8000 (nếu có) rồi chạy backend.
# Chạy từ thư mục nguyet-fin-engine HOẶC từ python-api đều được.

cd "$(dirname "$0")"
PID=$(lsof -nP -iTCP:8000 -sTCP:LISTEN 2>/dev/null | awk 'NR>1 {print $2}' | head -1)
if [ -n "$PID" ]; then
  echo "Đang dừng tiến trình $PID trên port 8000..."
  kill -9 "$PID"
  sleep 2
fi
echo "Khởi động uvicorn trên http://127.0.0.1:8000"
exec uvicorn main:app --reload --port 8000
